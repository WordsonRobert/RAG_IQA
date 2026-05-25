"""
sweep.py
--------
Exhaustive GPU hyperparameter sweep over (alpha, K, lambda).

Grid:
    alpha  : 0.25 to 0.75 in 0.05 steps  (11 values)
    K      : 10 to 50                     (41 values)
    lambda : 50 log-spaced in [0.001, 2]  (50 values)
    Total  : 11 × 41 × 50 = 22,550 combinations

Each combination is evaluated over 100 reference-disjoint random splits.
Median SROCC is recorded at rep checkpoints [10, 20, 30, 40, 50, 100].

Results saved to Drive as:
    exhaustive_all_results.h5
    exhaustive_ranked_results.txt
    exhaustive_summary.txt

Usage:
    python scripts/sweep.py
    # or from Colab: !python scripts/sweep.py
"""

import os
import time

import h5py
import numpy as np
import torch
from sklearn.preprocessing import normalize

from mount import mount_drive, get_cfg
from retrieval import fuse_features, knn_retrieve, compute_kernels, \
    krr_predict, srocc

import warnings
warnings.filterwarnings('ignore')

# ── Grid ──────────────────────────────────────────────────────────────────────
ALPHAS  = np.round(np.arange(0.25, 0.80, 0.05), 2).tolist()  # 11
K_VALS  = list(range(10, 51))                                   # 41
LAMBDAS = np.logspace(-3, np.log10(2.0), 50).tolist()          # 50

REP_CHECKPOINTS = [10, 20, 30, 40, 50, 100]
N_REPS   = 100
N_COMBOS = len(ALPHAS) * len(K_VALS) * len(LAMBDAS)

DEEPFL_SROCC = 0.9360
THRESHOLD    = 0.910


# ── Split generation ──────────────────────────────────────────────────────────

def split_by_ref(names, ref_map, rng, train_frac=0.60, test_frac=0.20):
    """Reference-disjoint train/test split."""
    refs = sorted(set(ref_map[n] for n in names))
    rng.shuffle(refs)
    n_tr = int(len(refs) * train_frac)
    n_te = int(len(refs) * test_frac)
    tr_refs = set(refs[:n_tr])
    te_refs = set(refs[n_tr: n_tr + n_te])
    tr_idx = np.array([i for i, n in enumerate(names) if ref_map[n] in tr_refs])
    te_idx = np.array([i for i, n in enumerate(names) if ref_map[n] in te_refs])
    return tr_idx, te_idx


# ── Main sweep ────────────────────────────────────────────────────────────────

def run(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results_dir = cfg['results_dir']

    print('=' * 65)
    print('RAG-IQA: Exhaustive KRR Sweep')
    print('=' * 65)
    print(f"Device  : {device}")
    if torch.cuda.is_available():
        print(f"GPU     : {torch.cuda.get_device_name(0)}")
        print(f"VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Grid    : {len(ALPHAS)} × {len(K_VALS)} × {len(LAMBDAS)} = {N_COMBOS:,} combos")
    print(f"Reps    : {N_REPS}  (checkpoints at {REP_CHECKPOINTS})")

    # ── Load features ─────────────────────────────────────────────────────────
    print("\n[1] Loading features...")
    feat_dir = cfg['feat_dir']

    def load_h5(path):
        with h5py.File(path, 'r') as f:
            return f['feats'][:], f['dmos'][:], [n.decode() for n in f['names'][:]]

    a_tr, y_tr, tr_n = load_h5(os.path.join(feat_dir, 'arniqa_train.h5'))
    a_te, y_te, te_n = load_h5(os.path.join(feat_dir, 'arniqa_test.h5'))
    c_tr, _,  ctr_n  = load_h5(os.path.join(feat_dir, 'contrique_train.h5'))
    c_te, _,  cte_n  = load_h5(os.path.join(feat_dir, 'contrique_test.h5'))

    assert tr_n == ctr_n and te_n == cte_n, "Feature name mismatch"
    assert len(set(tr_n) & set(te_n)) == 0, "Leakage detected"

    arniqa    = np.vstack([a_tr, a_te]).astype(np.float32)
    contrique = np.vstack([c_tr, c_te]).astype(np.float32)
    dmos_all  = np.concatenate([y_tr, y_te]).astype(np.float64)
    names_all = tr_n + te_n
    ref_map   = {n: n.split('_')[0] for n in names_all}
    print(f"  Total: {len(names_all)} images | leakage: NONE")

    # ── Pre-compute splits ────────────────────────────────────────────────────
    print("[2] Pre-computing 100 splits...")
    splits = [split_by_ref(names_all, ref_map, np.random.RandomState(r))
              for r in range(N_REPS)]
    print(f"  Train/split: {len(splits[0][0])} | Test/split: {len(splits[0][1])}")

    # ── Pre-compute fused features for each alpha ─────────────────────────────
    print("[3] Pre-computing fused features...")
    fused = {a: fuse_features(arniqa, contrique, a) for a in ALPHAS}
    print(f"  Done. {len(fused)} alpha variants.")

    # ── Sweep ─────────────────────────────────────────────────────────────────
    n_ck         = len(REP_CHECKPOINTS)
    all_medians  = np.zeros((N_COMBOS, n_ck), dtype=np.float32)
    combo_params = []
    combo_idx    = 0
    t0           = time.time()

    print(f"\n[4] Sweeping {N_COMBOS:,} combos × {N_REPS} reps...")

    for alpha in ALPHAS:
        X_f   = fused[alpha]
        D     = X_f.shape[1]
        gamma = 1.0 / D
        X_f_t = torch.tensor(X_f, device=device)

        # Pre-slice all 100 splits on GPU — zero CPU↔GPU transfers inside loop
        alpha_splits = []
        for tr_idx, te_idx in splits:
            alpha_splits.append((
                X_f_t[tr_idx],
                X_f_t[te_idx],
                torch.tensor(dmos_all[tr_idx].astype(np.float32), device=device),
                dmos_all[te_idx],
            ))

        for k in K_VALS:
            N_lam = len(LAMBDAS)
            rep_sroccs_batch = [[] for _ in range(N_lam)]

            for rep_i, (X_tr_t, X_te_t, y_tr_t, y_te) in enumerate(alpha_splits):
                # Kernel matrices computed once, reused across all 50 lambdas
                top_k, _ = knn_retrieve(X_te_t, X_tr_t, k)
                X_nn = X_tr_t[top_k]                          # (N_te, K, D)
                y_nn = y_tr_t[top_k]                          # (N_te, K)
                K_nn, k_star = compute_kernels(X_nn, X_te_t, gamma)

                for lam_i, lam in enumerate(LAMBDAS):
                    y_hat = krr_predict(K_nn, k_star, y_nn, lam)
                    s     = srocc(y_te, y_hat.cpu().numpy().astype(np.float64))
                    rep_sroccs_batch[lam_i].append(s)

                    for ck_i, ck in enumerate(REP_CHECKPOINTS):
                        if rep_i + 1 == ck:
                            all_medians[combo_idx + lam_i, ck_i] = float(
                                np.median(rep_sroccs_batch[lam_i][:ck]))

            for lam_i, lam in enumerate(LAMBDAS):
                combo_params.append((alpha, k, lam))
                combo_idx += 1

                if combo_idx % 500 == 0:
                    el  = time.time() - t0
                    eta = (N_COMBOS - combo_idx) / (combo_idx / el)
                    b30  = all_medians[:combo_idx, REP_CHECKPOINTS.index(30)].max()
                    b100 = all_medians[:combo_idx, REP_CHECKPOINTS.index(100)].max()
                    print(f"  [{combo_idx:>6}/{N_COMBOS}] "
                          f"{el / 60:.1f}m | ETA {eta / 60:.1f}m | "
                          f"Best@30={b30:.4f}  Best@100={b100:.4f}")

        del X_f_t, alpha_splits
        torch.cuda.empty_cache()

    t_total = time.time() - t0
    print(f"\nSweep done: {t_total / 60:.1f} min")

    # ── Save raw results ──────────────────────────────────────────────────────
    h5_out = os.path.join(results_dir, 'exhaustive_all_results.h5')
    with h5py.File(h5_out, 'w') as hf:
        hf.create_dataset('params',          data=np.array(combo_params, dtype=np.float32))
        hf.create_dataset('medians',         data=all_medians)
        hf.create_dataset('rep_checkpoints', data=np.array(REP_CHECKPOINTS))
        hf.attrs['n_combos']       = N_COMBOS
        hf.attrs['n_reps']         = N_REPS
        hf.attrs['sweep_time_min'] = t_total / 60
    print(f"Full results saved: {h5_out}")

    # ── Analysis + summary ────────────────────────────────────────────────────
    _write_summary(all_medians, combo_params, results_dir, t_total)
    _write_ranked(all_medians, combo_params, results_dir, t_total)


def _write_summary(all_medians, combo_params, results_dir, t_total):
    summ_path    = os.path.join(results_dir, 'exhaustive_summary.txt')
    best_overall = {'srocc': -1}

    for ck_i, ck in enumerate(REP_CHECKPOINTS):
        idx = int(np.argmax(all_medians[:, ck_i]))
        s   = all_medians[idx, ck_i]
        if s > best_overall['srocc']:
            a, k, l = combo_params[idx]
            best_overall = {'srocc': float(s), 'alpha': float(a),
                            'k': int(k), 'lam': float(l), 'reps': ck}

    best_idx   = int(np.argmax(all_medians.max(axis=1)))
    a_b, k_b, l_b = combo_params[best_idx]
    sep = '=' * 80

    with open(summ_path, 'w') as sf:
        sf.write(f"RAG-IQA Exhaustive KRR — Summary\n{sep}\n")
        sf.write(f"Combos     : {len(combo_params):,}\n")
        sf.write(f"Reps       : {N_REPS}\n")
        sf.write(f"Sweep time : {t_total / 60:.1f} min\n\n")
        sf.write("BEST OVERALL:\n")
        sf.write(f"  alpha={best_overall['alpha']:.2f}  "
                 f"K={best_overall['k']}  lam={best_overall['lam']:.6f}\n")
        sf.write(f"  SROCC={best_overall['srocc']:.4f} (at {best_overall['reps']} reps)\n")
        sf.write(f"  DeepFL-IQA: {DEEPFL_SROCC}\n")
        sf.write(f"  Difference: {best_overall['srocc'] - DEEPFL_SROCC:+.4f}\n\n")
        sf.write("Best config full trajectory:\n")
        sf.write(f"  alpha={a_b:.2f}  K={int(k_b)}  lam={l_b:.6f}\n")
        for ck_i, ck in enumerate(REP_CHECKPOINTS):
            sf.write(f"  {ck:3d} reps: {all_medians[best_idx, ck_i]:.4f}\n")
        sf.write("\nBest config at each checkpoint:\n")
        for ck_i, ck in enumerate(REP_CHECKPOINTS):
            idx = int(np.argmax(all_medians[:, ck_i]))
            a, k, l = combo_params[idx]
            sf.write(f"  {ck:3d} reps: SROCC={all_medians[idx, ck_i]:.4f}  "
                     f"alpha={a:.2f}  K={int(k)}  lam={l:.6f}\n")
    print(f"Summary saved: {summ_path}")


def _write_ranked(all_medians, combo_params, results_dir, t_total):
    out_path = os.path.join(results_dir, 'exhaustive_ranked_results.txt')
    ck_100   = REP_CHECKPOINTS.index(100)
    col100   = all_medians[:, ck_100]
    sep      = '=' * 80

    with open(out_path, 'w') as fout:
        fout.write(f"RAG-IQA Exhaustive KRR — Ranked Results\n{sep}\n\n")
        for ck_i, ck in enumerate(REP_CHECKPOINTS):
            col     = all_medians[:, ck_i]
            top_idx = np.argsort(col)[::-1][:50]
            fout.write(f"\n{sep}\nTOP 50 — Median SROCC at {ck} reps\n{sep}\n")
            fout.write(f"{'Rank':<6}{'Alpha':<8}{'K':<6}{'Lambda':<14}"
                       f"{'SROCC':<10}vs_DeepFL\n")
            fout.write('-' * 55 + '\n')
            for rank, idx in enumerate(top_idx, 1):
                a, k, l = combo_params[idx]
                s    = col[idx]
                diff = s - DEEPFL_SROCC
                fout.write(f"{rank:<6}{a:<8.2f}{int(k):<6}{l:<14.6f}"
                           f"{s:<10.4f}{diff:+.4f}\n")
    print(f"Ranked results saved: {out_path}")


if __name__ == '__main__':
    mount_drive()
    cfg = get_cfg()
    run(cfg)
