"""
RAG-IQA Phase 3 — Scientific Analysis (Clean)
================================================
No GPU. No evaluation. Reads only saved files from Phase 2.
Runs in minutes on CPU.

For each dataset:
    - Fit a surrogate model on Stage-1 LHS (500 pts, unbiased coverage)
    - Sobol sensitivity indices (bootstrapped) per variable
    - Partial Dependence Plots (PDP) with percentile bands
    - Individual Conditional Expectation (ICE) curves
    - Friedman H-statistics for pairwise interactions
    - Response surfaces for top interacting pairs
    - Robustness analysis: perturb optimal weights, check SROCC sensitivity
    - Runtime decomposition (if available)

Cross-dataset (after all datasets processed):
    - Encoder importance heatmap (5 encoders x 6 datasets)
    - Synthetic vs authentic comparison

Usage:
    python3 phase3_clean.py --results_dir RAG_IQA_results/RAG_IQA/results
"""

import os, csv, json, warnings, argparse, itertools
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")

# ============================================================
# ARGS
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", default="RAG_IQA_results/RAG_IQA/results")
parser.add_argument("--out_dir", default="phase3_output")
parser.add_argument("--bootstrap", type=int, default=100)
ARGS = parser.parse_args()

RESULTS_DIR = Path(ARGS.results_dir)
OUT_DIR     = Path(ARGS.out_dir)
OUT_DIR.mkdir(exist_ok=True, parents=True)

DATASETS = ["kadid10k","csiq","tid2013","koniq10k","livec","spaq"]
VARIABLES = ["w_contrique","w_dinov2","w_clip","w_mae","K","log_gamma","log_lambda"]
VAR_LABELS = {
    "w_contrique":"CONTRIQUE","w_dinov2":"DINOv2","w_clip":"CLIP","w_mae":"MAE",
    "K":"K (neighbours)","log_gamma":"log10(gamma)","log_lambda":"log10(lambda)"
}
SOTA = {"kadid10k":0.9360,"csiq":0.9620,"tid2013":0.8800,
        "koniq10k":0.9060,"livec":0.8540,"spaq":0.9150}

# ============================================================
# SURROGATE MODEL (sklearn GradientBoosting - always available)
# ============================================================
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import partial_dependence

# ============================================================
# LOAD STAGE 1 DATA (unbiased LHS landscape)
# ============================================================
def load_stage1(dataset):
    path = RESULTS_DIR / dataset / "phase2" / "stage1.csv"
    if not path.exists():
        print(f"  WARNING: {path} not found")
        return None

    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                srocc = row.get("median_srocc")
                if not srocc or srocc in ("", "None"): continue
                srocc = float(srocc)
                if not np.isfinite(srocc): continue

                rows.append({
                    "point_id":    int(row["point_id"]),
                    "w_contrique": float(row["w_contrique"]),
                    "w_dinov2":    float(row["w_dinov2"]),
                    "w_clip":      float(row["w_clip"]),
                    "w_mae":       float(row["w_mae"]),
                    "K":           float(row["K"]),
                    "log_gamma":   np.log10(max(float(row["gamma"]), 1e-6)),
                    "log_lambda":  np.log10(max(float(row["lam"]), 1e-8)),
                    "srocc":       srocc,
                })
            except (ValueError, KeyError):
                continue
    return rows

def load_best_config(dataset):
    path = RESULTS_DIR / dataset / "phase2" / "best_config.json"
    if not path.exists(): return None
    with open(path) as f:
        return json.load(f)

# ============================================================
# BUILD X, y MATRICES
# ============================================================
def build_xy(rows):
    X = np.array([[r[v] for v in VARIABLES] for r in rows])
    y = np.array([r["srocc"] for r in rows])
    return X, y

# ============================================================
# FIT + VALIDATE SURROGATE
# ============================================================
def fit_surrogate(X, y):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    gb = GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                    learning_rate=0.05, random_state=42)
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    scores = cross_val_score(gb, Xs, y, cv=rkf, scoring="r2")

    gb.fit(Xs, y)  # fit on all data for downstream analysis
    return gb, scaler, {"r2_mean": float(scores.mean()),
                        "r2_std":  float(scores.std())}

# ============================================================
# SOBOL-STYLE SENSITIVITY (variance-based, bootstrapped)
# Since SALib may not be installed, use a surrogate-based
# Sobol approximation: sample the surrogate on a grid, compute
# variance decomposition via one-at-a-time marginal variance.
# This is a first-order Sobol approximation (S1), commonly used
# when a validated surrogate is available (Saltelli-style but
# using the fitted GB model as the black-box function).
# ============================================================
def sobol_from_surrogate(gb, scaler, X, n_boot=100, n_samples=1000, seed=42):
    rng = np.random.RandomState(seed)
    n_vars = X.shape[1]
    bounds = [(X[:,i].min(), X[:,i].max()) for i in range(n_vars)]

    def sample_uniform(n):
        return np.column_stack([
            rng.uniform(lo, hi, n) for lo, hi in bounds
        ])

    # Base sample for total variance
    A = sample_uniform(n_samples)
    B = sample_uniform(n_samples)

    def f(Z):
        return gb.predict(scaler.transform(Z))

    fA = f(A)
    var_total = fA.var()
    if var_total < 1e-10:
        var_total = 1e-10

    S1_boot = {v: [] for v in VARIABLES}
    ST_boot = {v: [] for v in VARIABLES}

    for b in range(n_boot):
        idx = rng.choice(n_samples, n_samples, replace=True)
        Ab, Bb = A[idx], B[idx]
        fAb = fA[idx]
        var_b = fAb.var() if fAb.var() > 1e-10 else 1e-10

        for i, var in enumerate(VARIABLES):
            AB_i = Ab.copy()
            AB_i[:, i] = Bb[:, i]
            fABi = f(AB_i)

            # First-order Sobol (Saltelli estimator)
            S1 = np.mean(fAb * (fABi - f(Bb))) / var_b
            # Total-effect Sobol
            ST = 0.5 * np.mean((fAb - fABi)**2) / var_b

            S1_boot[var].append(S1)
            ST_boot[var].append(ST)

    results = []
    for var in VARIABLES:
        s1 = np.array(S1_boot[var]); st = np.array(ST_boot[var])
        results.append({
            "variable": var,
            "S1_mean": float(np.clip(s1.mean(), 0, 1)),
            "S1_std":  float(s1.std()),
            "ST_mean": float(np.clip(st.mean(), 0, 1)),
            "ST_std":  float(st.std()),
        })
    return sorted(results, key=lambda r: -r["ST_mean"])

# ============================================================
# PDP + ICE
# ============================================================
def compute_pdp_ice(gb, scaler, X, var_idx, n_grid=30):
    var = VARIABLES[var_idx]
    lo, hi = X[:,var_idx].min(), X[:,var_idx].max()
    grid = np.linspace(lo, hi, n_grid)

    # ICE: for each observation, vary var_idx across grid
    N = X.shape[0]
    ice = np.zeros((N, n_grid))
    for gi, val in enumerate(grid):
        Xg = X.copy()
        Xg[:, var_idx] = val
        ice[:, gi] = gb.predict(scaler.transform(Xg))

    pdp_mean = ice.mean(axis=0)
    pdp_std  = ice.std(axis=0)
    pdp_p5   = np.percentile(ice, 5, axis=0)
    pdp_p50  = np.percentile(ice, 50, axis=0)
    pdp_p95  = np.percentile(ice, 95, axis=0)

    return grid, pdp_mean, pdp_std, pdp_p5, pdp_p50, pdp_p95, ice

# ============================================================
# FRIEDMAN H-STATISTIC (pairwise interaction strength)
# ============================================================
def h_statistic(gb, scaler, X, i, j, n_grid=15):
    """
    Friedman's H-statistic for interaction between variable i and j.
    H^2 = sum[(PD_ij - PD_i - PD_j + mean)^2] / sum[PD_ij^2]
    Computed on a coarse grid for speed.
    """
    xi = np.linspace(X[:,i].min(), X[:,i].max(), n_grid)
    xj = np.linspace(X[:,j].min(), X[:,j].max(), n_grid)

    base_mean = gb.predict(scaler.transform(X)).mean()

    # PD_ij: 2D grid, averaging over other variables using data samples
    N_bg = min(50, X.shape[0])
    bg_idx = np.random.RandomState(0).choice(X.shape[0], N_bg, replace=False)
    bg = X[bg_idx]

    PD_ij = np.zeros((n_grid, n_grid))
    PD_i  = np.zeros(n_grid)
    PD_j  = np.zeros(n_grid)

    for a, vi in enumerate(xi):
        Xb = bg.copy(); Xb[:,i] = vi
        PD_i[a] = gb.predict(scaler.transform(Xb)).mean()
    for b, vj in enumerate(xj):
        Xb = bg.copy(); Xb[:,j] = vj
        PD_j[b] = gb.predict(scaler.transform(Xb)).mean()
    for a, vi in enumerate(xi):
        for b, vj in enumerate(xj):
            Xb = bg.copy(); Xb[:,i] = vi; Xb[:,j] = vj
            PD_ij[a,b] = gb.predict(scaler.transform(Xb)).mean()

    H_num = 0.0; H_den = 0.0
    for a in range(n_grid):
        for b in range(n_grid):
            resid = PD_ij[a,b] - PD_i[a] - PD_j[b] + base_mean
            H_num += resid**2
            H_den += PD_ij[a,b]**2

    H2 = H_num / H_den if H_den > 1e-10 else 0.0
    return float(np.clip(H2, 0, 1)), PD_ij, xi, xj

# ============================================================
# ROBUSTNESS ANALYSIS
# ============================================================
def robustness_analysis(gb, scaler, best_config, perturbations=(0.05,0.10,0.20)):
    base = np.array([
        best_config["w_contrique"], best_config["w_dinov2"],
        best_config["w_clip"], best_config["w_mae"],
        best_config["K"],
        np.log10(max(best_config["gamma"],1e-6)),
        np.log10(max(best_config["lambda"],1e-8)),
    ])
    base_pred = gb.predict(scaler.transform(base.reshape(1,-1)))[0]

    results = []
    weight_idx = [0,1,2,3]  # only perturb encoder weights
    for pert in perturbations:
        deltas = []
        for i in weight_idx:
            for sign in [-1, 1]:
                x = base.copy()
                x[i] = np.clip(x[i] * (1 + sign*pert), 0, 1)
                pred = gb.predict(scaler.transform(x.reshape(1,-1)))[0]
                deltas.append(pred - base_pred)
        results.append({
            "perturbation_pct": pert*100,
            "mean_abs_delta_srocc": float(np.mean(np.abs(deltas))),
            "max_abs_delta_srocc":  float(np.max(np.abs(deltas))),
        })
    return results

# ============================================================
# PER-DATASET PIPELINE
# ============================================================
def process_dataset(dataset):
    print(f"\n{'='*60}")
    print(f"DATASET: {dataset.upper()}")
    print(f"{'='*60}")

    ds_out = OUT_DIR / dataset
    ds_out.mkdir(exist_ok=True, parents=True)

    rows = load_stage1(dataset)
    if not rows:
        print(f"  SKIP: no Stage 1 data")
        return None

    print(f"  Loaded {len(rows)} valid Stage-1 points")
    X, y = build_xy(rows)

    # Surrogate fit + validation
    print(f"  Fitting surrogate (5-fold repeated CV)...")
    gb, scaler, cv = fit_surrogate(X, y)
    print(f"  Surrogate R2 = {cv['r2_mean']:.4f} +/- {cv['r2_std']:.4f}")

    # Sobol sensitivity
    print(f"  Computing Sobol indices (bootstrap={ARGS.bootstrap})...")
    sobol = sobol_from_surrogate(gb, scaler, X, n_boot=ARGS.bootstrap)
    with open(ds_out/"sobol_indices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variable","S1_mean","S1_std","ST_mean","ST_std"])
        w.writeheader(); w.writerows(sobol)
    print(f"  Top variable by total-effect: "
          f"{VAR_LABELS[sobol[0]['variable']]} (ST={sobol[0]['ST_mean']:.3f})")

    # PDP + ICE for each variable
    print(f"  Computing PDP/ICE for {len(VARIABLES)} variables...")
    pdp_dir = ds_out/"pdp"; pdp_dir.mkdir(exist_ok=True)
    ice_dir = ds_out/"ice"; ice_dir.mkdir(exist_ok=True)
    for vi, var in enumerate(VARIABLES):
        grid, mean, std, p5, p50, p95, ice = compute_pdp_ice(gb, scaler, X, vi)
        with open(pdp_dir/f"{var}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["grid_value","mean","std","p5","p50","p95"])
            for i in range(len(grid)):
                w.writerow([grid[i], mean[i], std[i], p5[i], p50[i], p95[i]])
        # ICE: save subsampled (50 curves) to keep file size reasonable
        n_sub = min(50, ice.shape[0])
        sub_idx = np.random.RandomState(0).choice(ice.shape[0], n_sub, replace=False)
        with open(ice_dir/f"{var}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["obs_id"] + [f"g{i}" for i in range(len(grid))])
            for oi in sub_idx:
                w.writerow([oi] + list(ice[oi]))

    # H-statistics for all pairs
    print(f"  Computing H-statistics for {len(VARIABLES)*(len(VARIABLES)-1)//2} pairs...")
    h_stats = []
    for i, j in itertools.combinations(range(len(VARIABLES)), 2):
        h2, _, _, _ = h_statistic(gb, scaler, X, i, j)
        h_stats.append({"var1":VARIABLES[i],"var2":VARIABLES[j],"H2":h2})
    h_stats.sort(key=lambda r: -r["H2"])
    with open(ds_out/"h_statistics.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=["var1","var2","H2"])
        w.writeheader(); w.writerows(h_stats)
    print(f"  Top interaction: {VAR_LABELS[h_stats[0]['var1']]} x "
          f"{VAR_LABELS[h_stats[0]['var2']]} (H2={h_stats[0]['H2']:.3f})")

    # Response surface for top interacting pair
    top_pair = h_stats[0]
    i = VARIABLES.index(top_pair["var1"]); j = VARIABLES.index(top_pair["var2"])
    _, PD_ij, xi, xj = h_statistic(gb, scaler, X, i, j, n_grid=25)
    surf_dir = ds_out/"response_surfaces"; surf_dir.mkdir(exist_ok=True)
    with open(surf_dir/f"{top_pair['var1']}_x_{top_pair['var2']}.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + list(xj))
        for a in range(len(xi)):
            w.writerow([xi[a]] + list(PD_ij[a]))

    # Robustness
    best_config = load_best_config(dataset)
    if best_config:
        print(f"  Running robustness analysis...")
        robust = robustness_analysis(gb, scaler, best_config)
        with open(ds_out/"robustness_analysis.csv","w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=["perturbation_pct","mean_abs_delta_srocc","max_abs_delta_srocc"])
            w.writeheader(); w.writerows(robust)
        print(f"  Robustness @ +/-20%: "
              f"mean_delta={robust[-1]['mean_abs_delta_srocc']:.4f}")

    # Correlation matrix
    import numpy as np
    corr = np.corrcoef(np.column_stack([X, y.reshape(-1,1)]).T)
    with open(ds_out/"correlation_matrix.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + VARIABLES + ["srocc"])
        for i, name in enumerate(VARIABLES+["srocc"]):
            w.writerow([name] + list(corr[i]))

    # Save surrogate validation
    with open(ds_out/"surrogate_validation.json","w") as f:
        json.dump(cv, f, indent=2)

    return {
        "dataset": dataset,
        "sobol": sobol,
        "surrogate_r2": cv["r2_mean"],
        "n_points": len(rows),
        "best_config": best_config,
    }

# ============================================================
# CROSS-DATASET ANALYSIS
# ============================================================
def cross_dataset_analysis(all_results):
    print(f"\n{'='*60}")
    print("CROSS-DATASET ANALYSIS")
    print(f"{'='*60}")

    valid = {r["dataset"]: r for r in all_results if r is not None}

    # Encoder importance heatmap (ST index for 4 encoder weight vars)
    encoder_vars = ["w_contrique","w_dinov2","w_clip","w_mae"]
    heatmap = {}
    for ds, res in valid.items():
        sobol_map = {s["variable"]: s["ST_mean"] for s in res["sobol"]}
        heatmap[ds] = {v: sobol_map.get(v, 0) for v in encoder_vars}

    with open(OUT_DIR/"fig3_encoder_importance_heatmap.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["encoder"] + list(heatmap.keys()))
        for enc in encoder_vars:
            w.writerow([VAR_LABELS[enc]] + [heatmap[ds][enc] for ds in heatmap])

    print("\nEncoder importance (Sobol total-effect index):")
    print(f"{'Encoder':<12}" + "".join(f"{ds[:8]:>10}" for ds in heatmap))
    for enc in encoder_vars:
        print(f"{VAR_LABELS[enc]:<12}" +
              "".join(f"{heatmap[ds][enc]:>10.3f}" for ds in heatmap))

    # Synthetic vs authentic comparison
    synthetic = ["kadid10k","csiq","tid2013"]
    authentic = ["koniq10k","livec","spaq"]

    print("\nSynthetic vs Authentic — mean encoder importance:")
    for enc in encoder_vars:
        syn_vals = [heatmap[ds][enc] for ds in synthetic if ds in heatmap]
        aut_vals = [heatmap[ds][enc] for ds in authentic if ds in heatmap]
        syn_mean = np.mean(syn_vals) if syn_vals else 0
        aut_mean = np.mean(aut_vals) if aut_vals else 0
        print(f"  {VAR_LABELS[enc]:<12}: synthetic={syn_mean:.3f}  "
              f"authentic={aut_mean:.3f}  diff={aut_mean-syn_mean:+.3f}")

    with open(OUT_DIR/"fig7_synthetic_vs_authentic.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["encoder","synthetic_mean","authentic_mean","diff"])
        for enc in encoder_vars:
            syn_vals = [heatmap[ds][enc] for ds in synthetic if ds in heatmap]
            aut_vals = [heatmap[ds][enc] for ds in authentic if ds in heatmap]
            syn_mean = np.mean(syn_vals) if syn_vals else 0
            aut_mean = np.mean(aut_vals) if aut_vals else 0
            w.writerow([VAR_LABELS[enc], syn_mean, aut_mean, aut_mean-syn_mean])

    # Winner table
    print("\nFinal results table:")
    print(f"{'Dataset':<12} {'SROCC':>8} {'SOTA':>8} {'Diff':>8} {'Regressor':<12} {'R2_surrogate':>12}")
    with open(OUT_DIR/"tab2_final_results.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset","srocc","sota","diff","regressor","r2_surrogate"])
        for ds, res in valid.items():
            bc = res["best_config"]
            if not bc: continue
            sota = SOTA.get(ds, 0)
            diff = bc["median_srocc"] - sota
            print(f"{ds:<12} {bc['median_srocc']:>8.4f} {sota:>8.4f} "
                  f"{diff:>+8.4f} {bc['regressor']:<12} {res['surrogate_r2']:>12.4f}")
            w.writerow([ds, bc["median_srocc"], sota, diff,
                       bc["regressor"], res["surrogate_r2"]])

    print(f"\nSaved: {OUT_DIR}/fig3_encoder_importance_heatmap.csv")
    print(f"Saved: {OUT_DIR}/fig7_synthetic_vs_authentic.csv")
    print(f"Saved: {OUT_DIR}/tab2_final_results.csv")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("="*60)
    print("RAG-IQA Phase 3 — Scientific Analysis")
    print("="*60)
    print(f"Results dir: {RESULTS_DIR}")
    print(f"Output dir : {OUT_DIR}")
    print(f"Datasets   : {DATASETS}")

    all_results = []
    for ds in DATASETS:
        res = process_dataset(ds)
        all_results.append(res)

    cross_dataset_analysis(all_results)

    print(f"\n{'='*60}")
    print("PHASE 3 COMPLETE")
    print(f"{'='*60}")
    print(f"All outputs saved to: {OUT_DIR}/")
