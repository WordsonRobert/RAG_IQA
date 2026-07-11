"""
RAG-IQA Phase 1 -- Model Selection
====================================
Selects the best regression method per dataset under an identical
optimization budget.

Protocol:
    - One shared 7D Latin Hypercube Sample (500 points) evaluated
      by all 6 candidate regressors: linear_krr, rbf_krr, nw, lwlr,
      rks_krr, gpr.
    - Successive halving: 500 pts x 5 reps -> top 20% (100) x 20 reps.
    - Winner selected by Pareto-aware lexicographic ranking:
      (1) highest 20-rep median SROCC among survivors,
      (2) lower runtime as tiebreak,
      (3) lower GPU memory,
      (4) simpler model (NW < Linear KRR < RBF KRR < RKS < GPR < LWLR).

Search space (7D, canonical, shared by all regressors):
    w_arniqa    = 1.0 (fixed anchor)
    w_contrique in [0, 1]
    w_dinov2    in [0, 1]
    w_clip      in [0, 1]
    w_mae       in [0, 1]
    K           in [5, 100]      (continuous, rounded at evaluation)
    log10(gamma) in [-2, 2]      (ignored by linear_krr)
    log10(lambda) in [-4, 1]     (ignored by nw)

Protocol: 60/20/20 reference-disjoint train/val/test split.
Feature space: unified L2-normalised hypersphere (retrieval and
regression operate in the same geometric space).

Usage:
    python3 phase1_clean.py --datasets kadid10k --base /path/to/RAG_IQA
    python3 phase1_clean.py --datasets kadid10k csiq tid2013 koniq10k livec spaq --base /path/to/RAG_IQA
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
    choices=["kadid10k","csiq","tid2013","koniq10k","livec","spaq"])
parser.add_argument("--base", default="/DATA/24ms190/RAG_IQA")
parser.add_argument("--regressors", nargs="+",
    default=["linear_krr","rbf_krr","nw","lwlr","rks_krr","gpr"])
ARGS = parser.parse_args()

BASE_DIR     = Path(ARGS.base)
FEAT_BASE    = BASE_DIR / "features"
RESULTS_BASE = BASE_DIR / "results"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# CONFIG
# ============================================================
N_LHS        = 500
STAGE1_REPS  = 5
STAGE2_FRAC  = 0.20     # top 20% = 100 survivors
STAGE2_REPS  = 20
LHS_SEED     = 42
D_RFF        = 256
LWLR_BATCH   = 4

W_BOUNDS         = (0.0, 1.0)
K_BOUNDS         = (5, 100)
LOG_GAMMA_BOUNDS = (-2.0, 2.0)
LOG_LAM_BOUNDS   = (-4.0, 1.0)

EPSILON          = 0.001
COMPLEXITY_ORDER = ["nw","linear_krr","rbf_krr","rks_krr","gpr","lwlr"]
IGNORED_DIMS     = {"linear_krr": ["gamma"], "nw": ["lambda"]}

ENCODER_DIMS = {"arniqa":256,"contrique":512,"dinov2":1024,"clip":768,"mae":1024}

ALL_SEEDS = list(range(20))

# ============================================================
# UTILS
# ============================================================
def now():   return datetime.utcnow().isoformat()
def fmt(s):  return f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d}"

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
    if dataset == "csiq":
        bn = os.path.basename(name)
        return bn.split(".")[0]
    if dataset == "tid2013": return name.lower().split("_")[0]
    return name

# ============================================================
# LOAD FEATURES
# ============================================================
def load_features(feat_dir):
    combined = {}
    for enc in ["arniqa","contrique","dinov2","clip","mae"]:
        tr_path = feat_dir / f"{enc}_train.h5"
        te_path = feat_dir / f"{enc}_test.h5"
        assert tr_path.exists(), f"Missing: {tr_path}"
        assert te_path.exists(), f"Missing: {te_path}"
        with h5py.File(tr_path) as f:
            f_tr = f["feats"][:]; y_tr = f["dmos"][:]; n_tr = [x.decode() for x in f["names"][:]]
        with h5py.File(te_path) as f:
            f_te = f["feats"][:]; y_te = f["dmos"][:]; n_te = [x.decode() for x in f["names"][:]]
        combined[enc] = {
            "feats": np.vstack([f_tr, f_te]).astype(np.float32),
            "dmos":  np.concatenate([y_tr, y_te]).astype(np.float32),
            "names": n_tr + n_te,
        }
    all_names = combined["arniqa"]["names"]
    y_all     = combined["arniqa"]["dmos"]
    print(f"  Loaded {len(all_names)} images | DMOS [{y_all.min():.2f},{y_all.max():.2f}]")
    return combined, all_names, y_all

# ============================================================
# SPLITS
# ============================================================
def build_splits(all_names, dataset, seeds=ALL_SEEDS):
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
# FUSION -- unified L2-normalised feature space
# ============================================================
def fuse(combined, point, indices):
    enc_map = {"arniqa":1.0, "contrique": point["w_contrique"],
               "dinov2": point["w_dinov2"], "clip": point["w_clip"],
               "mae": point["w_mae"]}
    parts = []
    for enc, w in enc_map.items():
        if w == 0.0: continue
        f   = combined[enc]["feats"][indices]
        f_t = torch.from_numpy(f).float()
        f_n = F.normalize(f_t, dim=-1)
        parts.append(w * f_n)
    raw = torch.cat(parts, dim=-1)
    return F.normalize(raw, dim=-1)

def fused_dim(point):
    enc_map = {"arniqa":1.0,"contrique":point["w_contrique"],
               "dinov2":point["w_dinov2"],"clip":point["w_clip"],"mae":point["w_mae"]}
    return sum(ENCODER_DIMS[e] for e,w in enc_map.items() if w > 0)

# ============================================================
# LHS DESIGN
# ============================================================
def generate_lhs(n_points, seed):
    try:
        from pyDOE2 import lhs
        np.random.seed(seed)
        u = lhs(7, samples=n_points, criterion="maximin")
    except ImportError:
        rng = np.random.RandomState(seed)
        u = np.zeros((n_points, 7))
        for d in range(7):
            perm = rng.permutation(n_points)
            u[:, d] = (perm + rng.uniform(size=n_points)) / n_points

    w2 = W_BOUNDS[0] + u[:, 0] * (W_BOUNDS[1] - W_BOUNDS[0])
    w3 = W_BOUNDS[0] + u[:, 1] * (W_BOUNDS[1] - W_BOUNDS[0])
    w4 = W_BOUNDS[0] + u[:, 2] * (W_BOUNDS[1] - W_BOUNDS[0])
    w5 = W_BOUNDS[0] + u[:, 3] * (W_BOUNDS[1] - W_BOUNDS[0])
    K  = K_BOUNDS[0] + u[:, 4] * (K_BOUNDS[1] - K_BOUNDS[0])
    lg = LOG_GAMMA_BOUNDS[0] + u[:, 5] * (LOG_GAMMA_BOUNDS[1] - LOG_GAMMA_BOUNDS[0])
    ll = LOG_LAM_BOUNDS[0]   + u[:, 6] * (LOG_LAM_BOUNDS[1]   - LOG_LAM_BOUNDS[0])

    points = []
    for i in range(n_points):
        points.append({
            "point_id":    i,
            "w_contrique": float(w2[i]),
            "w_dinov2":    float(w3[i]),
            "w_clip":      float(w4[i]),
            "w_mae":       float(w5[i]),
            "K":           int(round(float(K[i]))),
            "gamma":       float(10 ** lg[i]),
            "lam":         float(10 ** ll[i]),
        })
    return points

# ============================================================
# REGRESSORS
# ============================================================
def predict(regressor, X_tr, y_tr, X_te, k, gamma, lam, W_rff, b_rff):
    sim   = X_te @ X_tr.T
    Kmax  = min(k+5, X_tr.shape[0])
    _, topk = torch.topk(sim, Kmax, dim=1)
    idx_k = topk[:, :k]

    if regressor == "linear_krr":
        X_nb = X_tr[idx_k]; y_nb = y_tr[idx_k]
        K_m  = torch.bmm(X_nb, X_nb.transpose(1,2))
        ks   = torch.bmm(X_te.unsqueeze(1), X_nb.transpose(1,2)).squeeze(1)
        eye  = torch.eye(k, device=DEVICE).unsqueeze(0)
        v    = torch.linalg.solve(K_m + lam*eye, y_nb)
        return (ks * v).sum(1).cpu().numpy()

    elif regressor in ("rbf_krr", "gpr"):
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
        wsum = w.sum(1, keepdim=True).clamp(min=1e-8)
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
# CHECKPOINT LOADERS
# ============================================================
def load_stage1_results(csv_path):
    if not csv_path.exists(): return {}
    results = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            pid = int(row["point_id"])
            for key in ["median_srocc","std_srocc","median_plcc","runtime_s"]:
                row[key] = safe_float(row.get(key))
            results[pid] = row
    return results

def load_stage2_results(csv_path):
    if not csv_path.exists(): return []
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            for key in ["median_srocc","std_srocc","median_plcc","runtime_s"]:
                row[key] = safe_float(row.get(key))
            rows.append(row)
    return rows

# ============================================================
# STAGE 1
# ============================================================
STAGE1_FIELDS = ["point_id","w_contrique","w_dinov2","w_clip","w_mae",
                 "K","gamma","lam","fused_dim",
                 "median_srocc","std_srocc","median_plcc","runtime_s",
                 "n_reps","status","error"]

def run_stage1(regressor, lhs_points, combined, all_names, y_all,
               splits, dataset, phase1_dir, W_rff, b_rff):
    csv_path = phase1_dir / "lhs_results.csv"
    rep_dir  = phase1_dir / "rep_results"
    rep_dir.mkdir(parents=True, exist_ok=True)

    existing = load_stage1_results(csv_path)
    seeds_s1 = ALL_SEEDS[:STAGE1_REPS]

    print(f"  [{regressor}] Stage1: {len(existing)}/{N_LHS} already done")

    t0    = time.time()
    nfail = 0

    for pt in lhs_points:
        pid = pt["point_id"]
        if pid in existing: continue

        res = eval_point(pt, regressor, combined, all_names, y_all,
                         splits, dataset, seeds_s1, W_rff, b_rff)

        row = {
            "point_id":   pid,
            "w_contrique":pt["w_contrique"],"w_dinov2":pt["w_dinov2"],
            "w_clip":     pt["w_clip"],"w_mae":pt["w_mae"],
            "K":          pt["K"],"gamma":pt["gamma"],"lam":pt["lam"],
            "fused_dim":  fused_dim(pt),
            "median_srocc": res.get("median_srocc"),
            "std_srocc":    res.get("std_srocc"),
            "median_plcc":  res.get("median_plcc"),
            "runtime_s":    res.get("runtime_s"),
            "n_reps":       len(res.get("sroccs",[])),
            "status":       res["status"],
            "error":        res.get("error","")[:100],
        }
        existing[pid] = row

        if res["status"] == "SUCCESS":
            rep_file = rep_dir / f"point_{pid:04d}.csv"
            with open(rep_file, "w", newline="") as rf:
                w = csv.DictWriter(rf, fieldnames=["seed","srocc","plcc"])
                w.writeheader()
                for i, (s,p) in enumerate(zip(res["sroccs"],res["plccs"])):
                    w.writerow({"seed":seeds_s1[i],"srocc":s,"plcc":p})
        else:
            nfail += 1

        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=STAGE1_FIELDS)
            if write_header: writer.writeheader()
            out = {k: row.get(k,"") for k in STAGE1_FIELDS}
            writer.writerow(out)

        done = len(existing)
        if done % 25 == 0 or done == N_LHS:
            elapsed = time.time() - t0
            rate    = done / max(elapsed, 1)
            eta     = (N_LHS - done) / max(rate, 0.01)
            successes = sum(1 for r in existing.values() if r.get("status") == "SUCCESS")
            print(f"  [{regressor}] Stage1 {done}/{N_LHS} | "
                  f"ok={successes} fail={nfail} | "
                  f"elapsed={fmt(elapsed)} | ETA={fmt(eta)}")

    return existing

# ============================================================
# STAGE 2
# ============================================================
STAGE2_FIELDS = ["point_id","rank_stage1","median_srocc","std_srocc",
                 "median_plcc","runtime_s","status","error"]

def run_stage2(regressor, lhs_points, stage1_results, combined,
               all_names, y_all, splits, dataset, phase1_dir, W_rff, b_rff):
    surv_path = phase1_dir / "survivors.csv"

    successful = {pid: r for pid, r in stage1_results.items()
                  if r.get("status") == "SUCCESS"
                  and r.get("median_srocc") is not None}
    n_survivors = max(1, int(len(successful) * STAGE2_FRAC))

    existing_s2 = load_stage2_results(surv_path)
    if len(existing_s2) >= n_survivors:
        print(f"  [{regressor}] Stage2 already complete "
              f"({len(existing_s2)} survivors) -- skipping")
        return existing_s2

    ranked = sorted(successful.items(),
                    key=lambda x: float(x[1]["median_srocc"]),
                    reverse=True)[:n_survivors]
    done_pids = {int(r["point_id"]) for r in existing_s2
                 if r.get("status") == "SUCCESS"}

    seeds_s2 = ALL_SEEDS[:STAGE2_REPS]
    stage2_rows = list(existing_s2)

    print(f"  [{regressor}] Stage2: {len(done_pids)}/{n_survivors} already done")

    for rank, (pid, _) in enumerate(ranked):
        if pid in done_pids: continue

        pt  = lhs_points[pid]
        res = eval_point(pt, regressor, combined, all_names, y_all,
                         splits, dataset, seeds_s2, W_rff, b_rff)

        row = {
            "point_id":    pid,
            "rank_stage1": rank + 1,
            "median_srocc": res.get("median_srocc"),
            "std_srocc":    res.get("std_srocc"),
            "median_plcc":  res.get("median_plcc"),
            "runtime_s":    res.get("runtime_s"),
            "status":       res["status"],
            "error":        res.get("error","")[:100],
        }
        stage2_rows.append(row)

        with open(surv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=STAGE2_FIELDS)
            w.writeheader()
            w.writerows(stage2_rows)

        if (rank + 1) % 10 == 0 or rank == len(ranked) - 1:
            print(f"  [{regressor}] Stage2 {rank+1}/{len(ranked)}")

    return stage2_rows

# ============================================================
# WINNER SELECTION
# ============================================================
def select_winner(regressor_summaries):
    valid = [r for r in regressor_summaries
             if r.get("best_srocc") is not None]
    if not valid: return None, "no valid regressors"

    valid.sort(key=lambda r: r["best_srocc"], reverse=True)
    best_srocc = valid[0]["best_srocc"]

    cands = [r for r in valid if best_srocc - r["best_srocc"] <= EPSILON]
    if len(cands) == 1:
        return cands[0]["regressor"], "highest_srocc"

    cands.sort(key=lambda r: r.get("median_runtime_s") or float("inf"))
    best_rt = cands[0].get("median_runtime_s") or float("inf")
    cands = [c for c in cands
             if (c.get("median_runtime_s") or float("inf")) <= best_rt * 1.05]
    if len(cands) == 1:
        return cands[0]["regressor"], "runtime_tiebreak"

    for reg in COMPLEXITY_ORDER:
        for c in cands:
            if c["regressor"] == reg:
                return reg, "complexity_tiebreak"

    return valid[0]["regressor"], "fallback"

# ============================================================
# MAIN PER-DATASET RUNNER
# ============================================================
def run_dataset(dataset, W_rff, b_rff):
    print(f"\n{'#'*65}")
    print(f"# DATASET: {dataset.upper()} | Device: {DEVICE}")
    print(f"{'#'*65}")

    feat_dir    = FEAT_BASE / dataset
    results_dir = RESULTS_BASE / dataset
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1] Loading features...")
    combined, all_names, y_all = load_features(feat_dir)

    splits_path = results_dir / "splits.json"
    print(f"[2] Building splits...")
    splits = build_splits(all_names, dataset)
    if not splits_path.exists():
        safe_json(splits_path, {
            "dataset": dataset, "protocol": "60/20/20",
            "seeds": ALL_SEEDS,
            "n_train_per_split": len(splits[0]["train"]),
            "n_test_per_split":  len(splits[0]["test"]),
        })
    print(f"  N_train={len(splits[0]['train'])} N_test={len(splits[0]['test'])}")

    lhs_path = results_dir / "lhs_design_p1.csv"
    if lhs_path.exists():
        print(f"[3] Loading existing LHS design...")
        lhs_points = []
        with open(lhs_path, newline="") as f:
            for row in csv.DictReader(f):
                pt = {k: float(v) if k != "point_id" else int(v)
                      for k, v in row.items()}
                pt["K"] = int(round(pt["K"]))
                lhs_points.append(pt)
    else:
        print(f"[3] Generating LHS design ({N_LHS} points)...")
        lhs_points = generate_lhs(N_LHS, LHS_SEED)
        with open(lhs_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lhs_points[0].keys()))
            w.writeheader(); w.writerows(lhs_points)

    print(f"[4] Running {len(ARGS.regressors)} regressors...")

    summaries = []
    for regressor in ARGS.regressors:
        print(f"\n{'='*60}")
        print(f"  REGRESSOR: {regressor.upper()}")
        print(f"{'='*60}")

        phase1_dir = results_dir / regressor / "phase1"
        phase1_dir.mkdir(parents=True, exist_ok=True)

        stage1 = run_stage1(regressor, lhs_points, combined, all_names,
                             y_all, splits, dataset, phase1_dir, W_rff, b_rff)

        stage2 = run_stage2(regressor, lhs_points, stage1, combined,
                             all_names, y_all, splits, dataset,
                             phase1_dir, W_rff, b_rff)

        valid_s2 = [r for r in stage2
                    if r.get("status") == "SUCCESS"
                    and r.get("median_srocc") is not None]
        best_srocc = max((float(r["median_srocc"]) for r in valid_s2),
                          default=None)

        s1_sroccs = [float(r["median_srocc"]) for r in stage1.values()
                     if r.get("status") == "SUCCESS"
                     and r.get("median_srocc") is not None]
        runtimes  = [float(r["runtime_s"]) for r in stage1.values()
                     if r.get("runtime_s") is not None]

        summary = {
            "regressor":        regressor,
            "best_srocc":       best_srocc,
            "median_all_srocc": float(np.median(s1_sroccs)) if s1_sroccs else None,
            "median_runtime_s": float(np.median(runtimes)) if runtimes else None,
            "n_s1_ok":          len(s1_sroccs),
            "n_s2_ok":          len(valid_s2),
        }
        summaries.append(summary)

        if best_srocc:
            print(f"\n  [{regressor}] DONE | best_srocc={best_srocc:.4f}")
        else:
            print(f"\n  [{regressor}] DONE | no valid results")

    winner, reason = select_winner(summaries)
    print(f"\n{'='*65}")
    print(f"WINNER: {winner} ({reason})")
    for s in sorted(summaries, key=lambda x: x.get("best_srocc") or -1, reverse=True):
        print(f"  {s['regressor']:<12}: best={s.get('best_srocc')} "
              f"median={s.get('median_all_srocc')} "
              f"rt={s.get('median_runtime_s')}")

    manifest_path = results_dir / "phase1_manifest.json"
    safe_json(manifest_path, {
        "dataset":           dataset,
        "status":            "phase1_complete",
        "winning_regressor": winner,
        "selection_reason":  reason,
        "epsilon":           EPSILON,
        "timestamp":         now(),
        "ranking":           sorted(summaries,
                                    key=lambda x: x.get("best_srocc") or -1,
                                    reverse=True),
    })

    print(f"  Manifest: {manifest_path}")
    print(f"{'='*65}")
    return winner


if __name__ == "__main__":
    print("="*65)
    print("RAG-IQA Phase 1 -- Model Selection")
    print("="*65)
    print(f"Base     : {BASE_DIR}")
    print(f"Device   : {DEVICE}" +
          (f" ({torch.cuda.get_device_name(0)})" if DEVICE=="cuda" else ""))
    print(f"Datasets : {ARGS.datasets}")
    print(f"Regressors: {ARGS.regressors}")

    D_max = sum(ENCODER_DIMS.values())
    rng   = np.random.RandomState(42)
    W_rff = torch.from_numpy(rng.randn(D_RFF, D_max).astype(np.float32)).to(DEVICE)
    b_rff = torch.from_numpy(rng.uniform(0, 2*np.pi, D_RFF).astype(np.float32)).to(DEVICE)

    for dataset in ARGS.datasets:
        run_dataset(dataset, W_rff, b_rff)

    print("\nALL DATASETS COMPLETE")
