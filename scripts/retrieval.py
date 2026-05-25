"""
retrieval.py
------------
KNN retrieval and RBF kernel computation.
These are the core building blocks used by sweep.py.

Can also be run standalone to inspect nearest neighbours
for a given test image index.
"""

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import normalize


# ── Feature fusion ────────────────────────────────────────────────────────────

def fuse_features(arniqa: np.ndarray, contrique: np.ndarray,
                  alpha: float) -> np.ndarray:
    """
    Fuse ARNIQA and CONTRIQUE features.

    fused = [L2(arniqa) | alpha * L2(contrique)]

    At alpha=0 returns pure ARNIQA (256-dim).
    At alpha>0 returns 768-dim vector.

    alpha controls the relative contribution of CONTRIQUE.
    Optimal alpha found by sweep: 0.45–0.55.
    """
    an = normalize(arniqa,    axis=1, norm='l2').astype(np.float32)
    cn = normalize(contrique, axis=1, norm='l2').astype(np.float32)
    if alpha == 0.0:
        return an
    return np.hstack([an, cn * alpha])


# ── KNN retrieval ─────────────────────────────────────────────────────────────

def knn_retrieve(X_test: torch.Tensor, X_train: torch.Tensor,
                 k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Retrieve K nearest training neighbours for each test image
    by cosine similarity.

    Args:
        X_test:  (N_test,  D)  test features on GPU
        X_train: (N_train, D)  train features on GPU
        k:       number of neighbours

    Returns:
        top_k_indices: (N_test, K)  indices into X_train
        similarity:    (N_test, K)  cosine similarity scores
    """
    sim = torch.mm(
        F.normalize(X_test,  dim=1),
        F.normalize(X_train, dim=1).T
    )  # (N_test, N_train)
    similarity, top_k = torch.topk(sim, k, dim=1)
    return top_k, similarity


# ── RBF kernel computation ────────────────────────────────────────────────────

def compute_kernels(X_nn: torch.Tensor, X_test: torch.Tensor,
                    gamma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the K×K neighbour kernel matrix and K-dim test kernel vector.

    K_nn[i,j]  = exp(-gamma * ||x_i - x_j||^2)   shape: (N_test, K, K)
    k_star[i]  = exp(-gamma * ||x_test_i - x_j||^2) shape: (N_test, K)

    Args:
        X_nn:  (N_test, K, D)  neighbour feature vectors
        X_test: (N_test, D)    test feature vectors
        gamma: RBF bandwidth (1/D by convention)

    Returns:
        K_nn:   (N_test, K, K)
        k_star: (N_test, K)
    """
    dots = torch.bmm(X_nn, X_nn.transpose(1, 2))           # (N, K, K)
    sq   = (X_nn ** 2).sum(2, keepdim=True)                 # (N, K, 1)
    sq_dist_nn = (sq + sq.transpose(1, 2) - 2 * dots).clamp(min=0)
    K_nn = torch.exp(-gamma * sq_dist_nn)                   # (N, K, K)

    diff   = X_test.unsqueeze(1) - X_nn                     # (N, K, D)
    k_star = torch.exp(-gamma * (diff ** 2).sum(2))         # (N, K)

    return K_nn, k_star


# ── KRR prediction ────────────────────────────────────────────────────────────

def krr_predict(K_nn: torch.Tensor, k_star: torch.Tensor,
                y_nn: torch.Tensor, lam: float) -> torch.Tensor:
    """
    Solve local KRR and predict quality scores.

    Solves: (K_nn + lambda * I) alpha = y_nn
    Predicts: y_hat = k_star^T alpha

    Args:
        K_nn:   (N_test, K, K)
        k_star: (N_test, K)
        y_nn:   (N_test, K)    DMOS labels of neighbours
        lam:    regularisation parameter

    Returns:
        y_hat: (N_test,) predicted quality scores
    """
    k = K_nn.shape[1]
    eye = torch.eye(k, device=K_nn.device)
    alpha_v = torch.linalg.solve(
        K_nn + lam * eye, y_nn.unsqueeze(2)
    ).squeeze(2)                                             # (N, K)
    return (k_star * alpha_v).sum(1)                        # (N,)


# ── SROCC ─────────────────────────────────────────────────────────────────────

def srocc(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank-order correlation coefficient (no scipy dependency)."""
    def rank(x):
        tmp = np.argsort(x)
        r   = np.empty_like(tmp, dtype=np.float64)
        r[tmp] = np.arange(len(x))
        return r
    d = rank(y) - rank(y_pred)
    n = len(y)
    return float(1.0 - 6.0 * np.dot(d, d) / (n * (n * n - 1)))


# ── Standalone inspection ─────────────────────────────────────────────────────

def inspect_neighbours(test_idx: int, X_test: np.ndarray,
                       X_train: np.ndarray, train_names: list,
                       y_train: np.ndarray, k: int = 10,
                       alpha: float = 0.45):
    """
    Print the K nearest neighbours for a single test image.
    Useful for qualitative understanding of the retrieval.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Xt = torch.tensor(X_test[[test_idx]], device=device)
    Xr = torch.tensor(X_train,           device=device)

    top_k, sim = knn_retrieve(Xt, Xr, k)
    indices     = top_k[0].cpu().numpy()
    similarities = sim[0].cpu().numpy()

    print(f"\nNearest neighbours for test image {test_idx} "
          f"(alpha={alpha}, K={k}):")
    print(f"{'Rank':<6}{'Similarity':<14}{'DMOS':<10}{'Name'}")
    print('-' * 60)
    for rank, (idx, s) in enumerate(zip(indices, similarities), 1):
        print(f"{rank:<6}{s:<14.4f}{y_train[idx]:<10.3f}{train_names[idx]}")


if __name__ == '__main__':
    import os
    from mount import mount_drive, get_cfg
    from feature_extraction import fuse_features

    mount_drive()
    cfg = get_cfg()

    print("[retrieval] Loading features for inspection...")
    with h5py.File(os.path.join(cfg['feat_dir'], 'arniqa_train.h5'),    'r') as f:
        a_tr = f['feats'][:]
        y_tr = f['dmos'][:]
        tr_n = [n.decode() for n in f['names'][:]]
    with h5py.File(os.path.join(cfg['feat_dir'], 'arniqa_test.h5'),     'r') as f:
        a_te = f['feats'][:]
        y_te = f['dmos'][:]
    with h5py.File(os.path.join(cfg['feat_dir'], 'contrique_train.h5'), 'r') as f:
        c_tr = f['feats'][:]
    with h5py.File(os.path.join(cfg['feat_dir'], 'contrique_test.h5'),  'r') as f:
        c_te = f['feats'][:]

    ALPHA = 0.45
    X_train = fuse_features(a_tr, c_tr, ALPHA)
    X_test  = fuse_features(a_te, c_te, ALPHA)

    inspect_neighbours(
        test_idx=0, X_test=X_test, X_train=X_train,
        train_names=tr_n, y_train=y_tr, k=10, alpha=ALPHA
    )
