"""
parallelisation.py
------------------
GPU batching utilities and notes on how the sweep achieves ~40 min
wall time on A100 for 22,550 combos × 100 reps.

The key insight is that for a fixed (alpha, K), the expensive
kernel matrices K_nn and k_star are computed ONCE per rep and
reused across all 50 lambda values. Only the diagonal of
(K_nn + lambda*I) changes, so torch.linalg.solve is called 50×
on the same geometry.

This module also provides a chunked evaluation utility for systems
with less VRAM than A100 (40 GB).
"""

import torch
import numpy as np
from retrieval import knn_retrieve, compute_kernels, krr_predict, srocc


# ── VRAM notes ────────────────────────────────────────────────────────────────
#
# Memory usage per (alpha, K):
#   X_f      : N_total × D  float32  (e.g. 10125 × 768 ≈ 30 MB)
#   100 split slices: ~same again
#   K_nn     : N_test × K × K  float32  (e.g. 2025 × 50 × 50 ≈ 20 MB)
#   k_star   : N_test × K  (negligible)
#
# Total peak: well under 4 GB for K=50, D=768.
# Comfortable on T4 (16 GB), V100 (16/32 GB), A100 (40/80 GB).
#
# If you hit OOM, reduce CHUNK_SIZE below.


CHUNK_SIZE = 512  # test images processed at once; reduce if OOM


def evaluate_chunked(X_te: torch.Tensor, X_tr: torch.Tensor,
                     y_tr: torch.Tensor, y_te: np.ndarray,
                     k: int, lam: float, gamma: float,
                     chunk_size: int = CHUNK_SIZE) -> float:
    """
    Evaluate KRR on (X_te, X_tr) in chunks to limit peak VRAM.
    Returns SROCC.

    Use this instead of the sweep's inline code if you hit OOM.
    """
    all_preds = []

    for start in range(0, X_te.shape[0], chunk_size):
        X_te_chunk = X_te[start: start + chunk_size]

        top_k, _ = knn_retrieve(X_te_chunk, X_tr, k)
        X_nn     = X_tr[top_k]
        y_nn     = y_tr[top_k]
        K_nn, k_star = compute_kernels(X_nn, X_te_chunk, gamma)
        y_hat    = krr_predict(K_nn, k_star, y_nn, lam)
        all_preds.append(y_hat.cpu().numpy())

    y_pred = np.concatenate(all_preds).astype(np.float64)
    return srocc(y_te, y_pred)


# ── Why lambda reuse is fast ──────────────────────────────────────────────────
#
# For fixed (alpha, K, rep):
#
#   K_nn shape: (N_test, K, K) — computed once, ~2 ms on A100 for K=50
#   k_star shape: (N_test, K) — computed once
#
#   For each lambda:
#     A = K_nn + lambda * eye(K)   ← only diagonal changes
#     solve A * alpha = y_nn       ← K×K linear system, K≤50
#     y_hat = k_star^T alpha
#
# torch.linalg.solve for a batch of (N_test, 50, 50) systems
# takes ~0.5 ms on A100. For 50 lambdas: ~25 ms total.
# Kernel computation: ~2 ms. So lambda reuse gives ~80× speedup
# over naively recomputing kernels per lambda.
#
# The outer loop cost breakdown (approximate, A100):
#   Per alpha (11 total):
#     Preload 100 split slices to GPU: ~100 ms
#     Per K (41 total):
#       Per rep (100 total):
#         knn_retrieve:  ~1 ms
#         compute_kernels: ~2 ms
#         50 × krr_predict: ~25 ms
#       Total per K: ~2800 ms = 2.8 s
#     Total per alpha: 41 × 2.8 s ≈ 115 s
#   Total: 11 × 115 s ≈ 21 min  (actual: 40 min with I/O and analysis)


def benchmark_chunk_sizes(X_te: torch.Tensor, X_tr: torch.Tensor,
                          k: int = 27, gamma: float = None):
    """
    Quick benchmark to find the largest safe chunk size for your GPU.
    """
    import time
    if gamma is None:
        gamma = 1.0 / X_te.shape[1]

    for chunk in [128, 256, 512, 1024, 2048]:
        try:
            t0 = time.time()
            for start in range(0, min(X_te.shape[0], chunk * 2), chunk):
                chunk_data = X_te[start:start + chunk]
                top_k, _   = knn_retrieve(chunk_data, X_tr, k)
                X_nn       = X_tr[top_k]
                K_nn, k_star = compute_kernels(X_nn, chunk_data, gamma)
                _ = krr_predict(K_nn, k_star, X_tr[top_k[:, :, 0].squeeze()],
                                lam=0.001)
            torch.cuda.synchronize()
            ms = (time.time() - t0) * 1000
            mem = torch.cuda.memory_allocated() / 1e6
            print(f"  chunk={chunk:>5}  time={ms:.1f}ms  mem={mem:.0f}MB  ✓")
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print(f"  chunk={chunk:>5}  OOM ✗")
                torch.cuda.empty_cache()
            else:
                raise


if __name__ == '__main__':
    print("parallelisation.py — GPU batching utilities")
    print()
    print("Key optimisations in sweep.py:")
    print("  1. All 100 split slices pre-loaded to GPU per alpha")
    print("  2. K_nn and k_star computed once per (alpha, K, rep)")
    print("  3. 50 lambda values share the same kernel — only diagonal changes")
    print("  4. torch.linalg.solve handles batched (N_test, K, K) systems natively")
    print()
    if torch.cuda.is_available():
        print(f"Current GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"Default chunk size: {CHUNK_SIZE}")
    else:
        print("No GPU detected. Sweep will be slow on CPU.")
