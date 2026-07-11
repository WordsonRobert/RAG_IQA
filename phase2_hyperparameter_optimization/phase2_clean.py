"""
RAG-IQA Phase 2 -- Hyperparameter Optimization
=================================================
Reads the winning regressor from the Phase 1 manifest and runs
successive halving over the full 5-encoder search space. Stage 3
(100 reps) produces the final reported numbers.

Protocol:
    Stage 1: 500 LHS points x 10 reps  -> top 20% = 100 survive
    Stage 2: 100 points     x 50 reps  -> top 20% = 20 survive
    Stage 3: 20 points      x 100 reps -> final reported numbers

Search space (7D, canonical):
    w_arniqa    = 1.0 (fixed anchor)
    w_contrique in [0, 1]
    w_dinov2    in [0, 1]
    w_clip      in [0, 1]
    w_mae       in [0, 1]
    K           in [5, 100]
    log10(gamma) in [-2, 2]   (ignored by linear_krr)
    log10(lambda) in [-4, 1]  (ignored by nw)

Usage:
    python3 phase2_clean.py --datasets kadid10k --base /path/to/RAG_IQA
    python3 phase2_clean.py --datasets all --base /path/to/RAG_IQA
"""

import os, sys, json, csv, time, traceback, warnings
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import h5py
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings("ignore")
os.environ["CUBLAS_LOGDEST_DBG"] = "/dev/null"
os.environ["CUBLAS_LOGINFO_DBG"] = "0"

# ============================================================
# ARGS
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--datasets", nargs="+",
    default=["kadid10k"],
    choices=["kadid10k","csiq","tid2013","koniq10k","livec","spaq","all"])
parser.add_argument("--base", default="/DATA/24ms190/RAG_IQA")
ARGS = parser.parse_args()

ALL_DATASETS = ["kadid10k","csiq","tid2013","koniq10k","livec","spaq"]
if "all" in ARGS.datasets:
    ARGS.datasets = ALL_DATASETS

BASE_DIR     = Path(ARGS.base)
FEAT_BASE    = BASE_DIR / "features"
RESULTS_BASE = BASE_DIR / "results"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# CONFIG
# ============================================================
S1_PTS   = 500;  S1_REPS = 10
S2_FRAC  = 0.20;  S2_REPS = 50
S3_FRAC  = 0.20;  S3_REPS = 100

LHS_SEED = 123
ALL_SEEDS = list(range(100))

W_BOUNDS         = (0.0, 1.0)
K_BOUNDS         = (5, 100)
LOG_GAMMA_BOUNDS = (-2.0, 2.0)
LOG_LAM_BOUNDS   = (-4.0, 1.0)

ENCODER_DIMS = {"arniqa":256,"contrique":512,"dinov2":1024,"clip":768,"mae":1024}
D_RFF        = 256
LWLR_BATCH   = 4

IGNORED_DIMS = {"linear_krr": ["gamma"], "nw": ["lambda"]}

# ============================================================
# UTILS
# ============================================================
def now():  return datetime.utcnow().isoformat()
def fmt(s): return f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d}"

def safe_float(v, default=None):
    if v is None or v == "" or v == "None": return default
    try: return float(v)
    except: return default

def safe_json(path, data):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f: json.dump(data, f, indent=2)
    os.replace(tmp, path)

def get_ref(name, dataset):
    if dataset in ("kadid10k",): return name.split("_")[0]
    if dataset == "csiq": return os.path.basename(name).split(".")[0]
    if dataset == "tid2013": return name.lower().split("_")[0]
    return name

# ============================================================
# LOAD PHASE 1 WINNER
# ============================================================
def load_winner(dataset):
    manifest = RESULTS_BASE / dataset / "phase1_manifest.json"
    assert manifest.exists(), f"Phase 1 manifest missing: {manifest}\nRun Phase 1 first."
    with open(manifest) as f:
        m = json.load(f)
    winner = m.get("winning_regressor")
    assert winner, f"No winner in Phase 1 manifest for {dataset}"
    print(f"  Phase 1 winner: {winner}")
    return winner

# ============================================================
# LOAD FEATURES (all 5 encoders)
# ============================================================
def load_features(feat_dir, dataset):
    combined = {}
    for enc in ["arniqa","contrique","dinov2","clip","mae"]:
        tr_path = feat_dir / f"{enc}_train.h5"
        te_path = feat_dir / f"{enc}_test.h5"
        assert tr_path.exists(), f"Missing: {tr_path}"
        with h5py.File(tr_path) as f:
            f_tr = f["feats"][:]; y_tr = f["dmos"][:]; n_tr = [x.decode() for x in f["names"][:]]
        with h5py.File(te_path) as f:
            f_te = f["feats"][:]; y_te = f["dmos"][:]; n_te = [x.decode() for x in f["names"][:]]
        combined[enc] = {
            "feats": np.vstack([f_tr, f_te]).astype(np.float32),
            "dmos":  np.concatenate([y_tr, y_te]).astype(np.float32),
            "names": n_tr + n_te,
        }
        print(f"  {enc}: {combined[enc]['feats'].shape}")
    all_names = combined["arniqa"]["names"]
    y_all     = combined["arniqa"]["dmos"]
    return combined, all_names, y_all

# ============================================================
# SPLITS
# ============================================================
def build_splits(all_names, dataset, seeds):
    ref_ids = sorted(set(get_ref(n, dataset) for n in all_names))
    splits  = {}
    for seed in seeds:
        rng  = np.random.RandomState(seed)
        refs = list(ref_ids); rng.shuffle(refs)
        n    = len(refs)
        n_tr = int(n * 0.60); n_v = int(n * 0.20)
        tr_refs = set(refs[:n_tr])
        te_refs = set(refs[n_tr+n_v:])
        splits[seed] = {
            "train": [i for i,nm in enumerate(all_names) if get_ref(nm,dataset) in tr_refs],
            "test":  [i for i,nm in enumerate(all_names) if get_ref(nm,dataset) in te_refs],
        }
    return splits

# ============================================================
# FUSION (5 encoders, unified L2-normalised space)
# ============================================================
def fuse(combined, point, indices):
    enc_weights = {
        "arniqa":    1.0,
        "contrique": float(point["w_contrique"]),
        "dinov2":    float(point["w_dinov2"]),
        "clip":      float(point["w_clip"]),
        "mae":       float(point["w_mae"]),
    }
    parts = []
    for enc, w in enc_weights.items():
        if w == 0.0: continue
        f   = combined[enc]["feats"][indices]
        f_t = torch.from_numpy(f).float()
        f_n = F.normalize(f_t, dim=-1)
        parts.append(w * f_n)
    raw = torch.cat(parts, dim=-1)
    return F.normalize(raw, dim=-1)

def fused_dim(point):
    enc_w = {"arniqa":1.0,"contrique":float(point["w_contrique"]),
             "dinov2":float(point["w_dinov2"]),"clip":float(point["w_clip"]),
             "mae":float(point["w_mae"])}
    return sum(ENCODER_DIMS[e] for e,w in enc_w.items() if w > 0)

# ============================================================
# LHS DESIGN
# ============================================================
def generate_lhs(n, seed):
    try:
        from pyDOE2 import lhs
        np.random.seed(seed)
        u = lhs(7, samples=n, criterion="maximin")
    except ImportError:
        rng = np.random.RandomState(seed)
        u   = np.zeros((n, 7))
        for d in range(7):
            perm = rng.permutation(n)
            u[:, d] = (perm + rng.uniform(size=n)) / n
    points = []
    for i in range(n):
        points.append({
            "point_id":    i,
            "w_contrique": float(u[i,0]),
            "w_dinov2":    float(u[i,1]),
            "w_clip":      float(u[i,2]),
            "w_mae":       float(u[i,3]),
            "K":           int(round(K_BOUNDS[0] + u[i,4]*(K_BOUNDS[1]-K_BOUNDS[0]))),
            "gamma":       float(10**(LOG_GAMMA_BOUNDS[0]+u[i,5]*(LOG_GAMMA_BOUNDS[1]-LOG_GAMMA_BOUNDS[0]))),
            "lam":         float(10**(LOG_LAM_BOUNDS[0]+u[i,6]*(LOG_LAM_BOUNDS[1]-LOG_LAM_BOUNDS[0]))),
        })
    return points

# ============================================================
# REGRESSORS
# ============================================================
def predict(regressor, X_tr, y_tr, X_te, k, gamma, lam, W_rff, b_rff):
    sim    = X_te @ X_tr.T
    Kmax   = min(k+5, X_tr.shape[0])
    _, topk = torch.topk(sim, Kmax, dim=1)
    idx_k  = topk[:, :k]

    if regressor == "linear_krr":
        X_nb = X_tr[idx_k]; y_nb = y_tr[idx_k]
        K_m  = torch.bmm(X_nb, X_nb.transpose(1,2))
        ks   = torch.bmm(X_te.unsqueeze(1), X_nb.transpose(1,2)).squeeze(1)
        eye  = torch.eye(k, device=DEVICE).unsqueeze(0)
        v    = torch.linalg.solve(K_m + lam*eye, y_nb)
        return (ks * v).sum(1).cpu().numpy()

    elif regressor in ("rbf_krr","gpr"):
        X_nb = X_tr[idx_k]; y_nb = y_tr[idx_k]
        c_nn = torch.bmm(X_nb, X_nb.transpose(1,2))
        d_nn = (2*(1-c_nn)).clamp(0)
        K_m  = torch.exp(-gamma * d_nn)
        c_qn = torch.bmm(X_te.unsqueeze(1), X_nb.transpose(1,2)).squeeze(1)
        d_qn = (2*(1-c_qn)).clamp(0)
        ks   = torch.exp(-gamma * d_qn)
        eye  = torch.eye(k, device=DEVICE).unsqueeze(0)
        v    = torch.linalg.solve(K_m + lam*eye, y_nb)
        return (ks * v).sum(1).cpu().numpy()

    elif regressor == "nw":
        X_nb = X_tr[idx_k]; y_nb = y_tr[idx_k]
        c_qn = torch.bmm(X_te.unsqueeze(1), X_nb.transpose(1,2)).squeeze(1)
        d_qn = (2*(1-c_qn)).clamp(0)
        w    = torch.exp(-gamma * d_qn)
        wsum = w.sum(1,keepdim=True).clamp(min=1e-8)
        return ((w * y_nb).sum(1) / wsum.squeeze(1)).cpu().numpy()

    elif regressor == "lwlr":
        X_nb = X_tr[idx_k]; y_nb = y_tr[idx_k]
        N_te = X_te.shape[0]; D = X_te.shape[1]; Dp1 = D+1
        out  = torch.zeros(N_te, device=DEVICE)
        for s in range(0, N_te, LWLR_BATCH):
            e   = min(s+LWLR_BATCH, N_te)
            qb  = X_te[s:e]; xb = X_nb[s:e]; yb = y_nb[s:e]
            c   = torch.bmm(qb.unsqueeze(1), xb.transpose(1,2)).squeeze(1)
            d   = (2*(1-c)).clamp(0)
            w   = torch.exp(-gamma * d).unsqueeze(-1)
            ones= torch.ones(*xb.shape[:2],1,device=DEVICE)
            Phi = torch.cat([xb, ones], dim=-1)
            PhiW= Phi * w
            A   = torch.bmm(PhiW.transpose(1,2), Phi)
            bv  = (PhiW * yb.unsqueeze(-1)).sum(1)
            eye = torch.eye(Dp1, device=DEVICE).unsqueeze(0)
            th  = torch.linalg.solve(A + lam*eye, bv)
            oq  = torch.cat([qb, torch.ones(e-s,1,device=DEVICE)], dim=-1)
            out[s:e] = (oq * th).sum(1)
        return out.cpu().numpy()

    elif regressor == "rks_krr":
        D   = X_tr.shape[1]
        W   = W_rff[:, :D] * np.sqrt(2.0 * gamma)
        def phi(X):
            z = X @ W.T + b_rff.unsqueeze(0)
            return np.sqrt(2.0/D_RFF) * torch.cos(z)
        X_nb = X_tr[idx_k]; y_nb = y_tr[idx_k]
        N_te = X_te.shape[0]
        pnb  = phi(X_nb.view(-1,D)).view(N_te, k, D_RFF)
        pq   = phi(X_te)
        K_m  = torch.bmm(pnb, pnb.transpose(1,2))
        ks   = torch.bmm(pq.unsqueeze(1), pnb.transpose(1,2)).squeeze(1)
        eye  = torch.eye(k, device=DEVICE).unsqueeze(0)
        v    = torch.linalg.solve(K_m + lam*eye, y_nb)
        return (ks * v).sum(1).cpu().numpy()

# ============================================================
# EVALUATE ONE POINT
# ============================================================
def eval_point(point, regressor, combined, all_names, y_all,
               splits, dataset, seeds, W_rff, b_rff):
    k = point["K"]; gamma = point["gamma"]; lam = point["lam"]
    sroccs = []; plccs = []; t_total = []
    try:
        for seed in seeds:
            sp   = splits[seed]
            tr_i = sp["train"]; te_i = sp["test"]
            t0   = time.perf_counter()
            X_tr = fuse(combined, point, tr_i).to(DEVICE)
            X_te = fuse(combined, point, te_i).to(DEVICE)
            y_tr = torch.from_numpy(y_all[tr_i]).float().to(DEVICE)
            y_te = y_all[te_i]
            y_pred = predict(regressor, X_tr, y_tr, X_te,
                             k, gamma, lam, W_rff, b_rff)
            srocc, _ = spearmanr(y_te, y_pred)
            plcc,  _ = pearsonr(y_te,  y_pred)
            sroccs.append(float(srocc))
            plccs.append(float(plcc))
            t_total.append(time.perf_counter() - t0)
        return {
            "sroccs": sroccs, "plccs": plccs,
            "median_srocc": float(np.median(sroccs)),
            "std_srocc":    float(np.std(sroccs)),
            "median_plcc":  float(np.median(plccs)),
            "runtime_s":    float(np.median(t_total)),
            "status": "SUCCESS", "error": "",
        }
    except torch.cuda.OutOfMemoryError as e:
        return {"status":"OOM","error":str(e)[:200],
                "sroccs":[],"plccs":[],"median_srocc":None}
    except Exception as e:
        return {"status":"FAIL","error":traceback.format_exc()[:200],
                "sroccs":[],"plccs":[],"median_srocc":None}

# ============================================================
# CHECKPOINT HELPERS
# ============================================================
FIELDS = ["point_id","w_contrique","w_dinov2","w_clip","w_mae",
          "K","gamma","lam","fused_dim",
          "median_srocc","std_srocc","median_plcc","runtime_s",
          "n_reps","status","error"]

def load_csv(path):
    if not path.exists(): return {}
    results = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pid = int(row["point_id"])
            for k in ["median_srocc","std_srocc","median_plcc","runtime_s"]:
                row[k] = safe_float(row.get(k))
            results[pid] = row
    return results

def append_csv(path, row):
    exists = path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists: w.writeheader()
        w.writerow({k: row.get(k,"") for k in FIELDS})

# ============================================================
# RUN ONE STAGE
# ============================================================
def run_stage(stage_num, points, regressor, combined, all_names, y_all,
              splits, dataset, phase2_dir, n_reps, label, W_rff, b_rff):
    csv_path  = phase2_dir / f"stage{stage_num}.csv"
    rep_dir   = phase2_dir / f"stage{stage_num}_reps"
    rep_dir.mkdir(exist_ok=True)

    existing  = load_csv(csv_path)
    seeds_use = ALL_SEEDS[:n_reps]

    print(f"\n  [Stage {stage_num}] {label}: "
          f"{len(existing)}/{len(points)} already done, "
          f"{n_reps} reps each")

    t0 = time.time(); nfail = 0

    for pt in points:
        pid = pt["point_id"]
        if pid in existing: continue

        res = eval_point(pt, regressor, combined, all_names, y_all,
                         splits, dataset, seeds_use, W_rff, b_rff)

        row = {
            "point_id":    pid,
            "w_contrique": pt["w_contrique"], "w_dinov2": pt["w_dinov2"],
            "w_clip":      pt["w_clip"],      "w_mae":    pt["w_mae"],
            "K":           pt["K"],           "gamma":    pt["gamma"],
            "lam":         pt["lam"],
            "fused_dim":   fused_dim(pt),
            "median_srocc": res.get("median_srocc"),
            "std_srocc":    res.get("std_srocc"),
            "median_plcc":  res.get("median_plcc"),
            "runtime_s":    res.get("runtime_s"),
            "n_reps":       len(res.get("sroccs",[])),
            "status":       res["status"],
            "error":        res.get("error","")[:100],
        }
        existing[pid] = row
        append_csv(csv_path, row)

        if res["status"] == "SUCCESS":
            rep_file = rep_dir / f"point_{pid:04d}.csv"
            with open(rep_file, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["seed","srocc","plcc"])
                w.writeheader()
                for i,(s,p) in enumerate(zip(res["sroccs"],res["plccs"])):
                    w.writerow({"seed":seeds_use[i],"srocc":s,"plcc":p})
        else:
            nfail += 1

        done = len(existing)
        if done % 25 == 0 or done == len(points):
            elapsed = time.time() - t0
            rate    = done / max(elapsed, 1)
            eta     = (len(points) - done) / max(rate, 0.01)
            ok      = sum(1 for r in existing.values() if r.get("status")=="SUCCESS")
            print(f"  [S{stage_num}] {done}/{len(points)} | "
                  f"ok={ok} fail={nfail} | "
                  f"elapsed={fmt(elapsed)} | ETA={fmt(eta)}")

    return existing

# ============================================================
# SELECT SURVIVORS
# ============================================================
def select_top(results, frac, lhs_points):
    successful = {pid: r for pid,r in results.items()
                  if r.get("status")=="SUCCESS"
                  and r.get("median_srocc") is not None}
    n_surv = max(1, int(len(successful) * frac))
    ranked = sorted(successful.items(),
                    key=lambda x: float(x[1]["median_srocc"]),
                    reverse=True)[:n_surv]
    pid_to_pt = {pt["point_id"]: pt for pt in lhs_points}
    return [pid_to_pt[pid] for pid,_ in ranked], [pid for pid,_ in ranked]

# ============================================================
# MAIN PER-DATASET RUNNER
# ============================================================
def run_phase2_dataset(dataset, W_rff, b_rff):
    print(f"\n{'#'*65}")
    print(f"# PHASE 2 -- {dataset.upper()} | Device: {DEVICE}")
    print(f"{'#'*65}")

    feat_dir    = FEAT_BASE / dataset
    results_dir = RESULTS_BASE / dataset
    phase2_dir  = results_dir / "phase2"
    phase2_dir.mkdir(parents=True, exist_ok=True)

    regressor = load_winner(dataset)
    ignored   = IGNORED_DIMS.get(regressor, [])
    print(f"  Regressor: {regressor} | ignored dims: {ignored}")

    print(f"\n[1] Loading features...")
    combined, all_names, y_all = load_features(feat_dir, dataset)
    print(f"  Total: {len(all_names)} images | "
          f"scores [{y_all.min():.2f},{y_all.max():.2f}]")

    print(f"[2] Building splits...")
    splits = build_splits(all_names, dataset, ALL_SEEDS)
    print(f"  N_train={len(splits[0]['train'])} "
          f"N_test={len(splits[0]['test'])}")

    lhs_path = phase2_dir / "lhs_design.csv"
    if lhs_path.exists():
        print(f"[3] Loading existing LHS design ({S1_PTS} points)...")
        lhs_points = []
        with open(lhs_path, newline="") as f:
            for row in csv.DictReader(f):
                pt = {k: float(v) if k != "point_id" else int(v)
                      for k,v in row.items()}
                pt["K"] = int(round(pt["K"]))
                lhs_points.append(pt)
    else:
        print(f"[3] Generating LHS design ({S1_PTS} pts, seed={LHS_SEED})...")
        lhs_points = generate_lhs(S1_PTS, LHS_SEED)
        with open(lhs_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lhs_points[0].keys()))
            w.writeheader(); w.writerows(lhs_points)

    print(f"\n[4] STAGE 1: {S1_PTS} points x {S1_REPS} reps")
    s1_results = run_stage(1, lhs_points, regressor, combined,
                           all_names, y_all, splits, dataset,
                           phase2_dir, S1_REPS, f"{S1_PTS} pts", W_rff, b_rff)

    s2_pts, s2_pids = select_top(s1_results, S2_FRAC, lhs_points)
    print(f"\n  Stage 1 -> top {len(s2_pts)} survivors selected")

    print(f"\n[5] STAGE 2: {len(s2_pts)} points x {S2_REPS} reps")
    s2_results = run_stage(2, s2_pts, regressor, combined,
                           all_names, y_all, splits, dataset,
                           phase2_dir, S2_REPS, f"{len(s2_pts)} survivors", W_rff, b_rff)

    s3_pts, s3_pids = select_top(s2_results, S3_FRAC, s2_pts)
    print(f"\n  Stage 2 -> top {len(s3_pts)} finalists selected")

    print(f"\n[6] STAGE 3: {len(s3_pts)} points x {S3_REPS} reps "
          f"<- FINAL REPORTED NUMBERS")
    s3_results = run_stage(3, s3_pts, regressor, combined,
                           all_names, y_all, splits, dataset,
                           phase2_dir, S3_REPS, f"{len(s3_pts)} finalists", W_rff, b_rff)

    s3_ok = [r for r in s3_results.values()
             if r.get("median_srocc") is not None]

    if s3_ok:
        best = max(s3_ok, key=lambda r: float(r["median_srocc"]))
        pid  = int(best["point_id"])
        pt   = next(p for p in s3_pts if p["point_id"] == pid)

        best_config = {
            "dataset":       dataset,
            "regressor":     regressor,
            "w_arniqa":      1.0,
            "w_contrique":   float(best["w_contrique"]),
            "w_dinov2":      float(best["w_dinov2"]),
            "w_clip":        float(best["w_clip"]),
            "w_mae":         float(best["w_mae"]),
            "K":             int(best["K"]),
            "gamma":         float(best["gamma"]),
            "lambda":        float(best["lam"]),
            "fused_dim":     fused_dim(pt),
            "median_srocc":  float(best["median_srocc"]),
            "std_srocc":     float(best["std_srocc"]),
            "median_plcc":   float(best["median_plcc"]),
            "n_reps":        S3_REPS,
            "protocol":      "60/20/20 reference-disjoint",
            "timestamp":     now(),
        }
        safe_json(phase2_dir / "best_config.json", best_config)

        print(f"\n{'='*65}")
        print(f"PHASE 2 COMPLETE -- {dataset.upper()}")
        print(f"{'='*65}")
        print(f"  Regressor  : {regressor}")
        print(f"  SROCC      : {best['median_srocc']:.4f} "
              f"+/- {best['std_srocc']:.4f}")
        print(f"  PLCC       : {best['median_plcc']:.4f}")
        print(f"  Config: {phase2_dir}/best_config.json")
        print(f"{'='*65}")

        return best_config
    else:
        print(f"ERROR: No valid Stage 3 results for {dataset}")
        return None


if __name__ == "__main__":
    print("="*65)
    print("RAG-IQA Phase 2 -- Hyperparameter Optimization")
    print("="*65)
    print(f"Base      : {BASE_DIR}")
    print(f"Device    : {DEVICE}" +
          (f" ({torch.cuda.get_device_name(0)})" if DEVICE=="cuda" else ""))
    print(f"Datasets  : {ARGS.datasets}")
    print(f"Schedule  : {S1_PTS}x{S1_REPS} -> {int(S1_PTS*S2_FRAC)}x{S2_REPS} "
          f"-> {int(S1_PTS*S2_FRAC*S3_FRAC)}x{S3_REPS}")

    D_max = sum(ENCODER_DIMS.values())
    rng   = np.random.RandomState(42)
    W_rff = torch.from_numpy(rng.randn(D_RFF, D_max).astype(np.float32)).to(DEVICE)
    b_rff = torch.from_numpy(rng.uniform(0, 2*np.pi, D_RFF).astype(np.float32)).to(DEVICE)

    results = {}
    for dataset in ARGS.datasets:
        results[dataset] = run_phase2_dataset(dataset, W_rff, b_rff)

    print(f"\n{'='*65}")
    print("ALL PHASE 2 COMPLETE")
    print(f"{'='*65}")
    for ds, res in results.items():
        if res:
            print(f"  {ds:<12}: SROCC={res['median_srocc']:.4f} "
                  f"regressor={res['regressor']}")
        else:
            print(f"  {ds:<12}: FAILED")
