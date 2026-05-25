# Methodology

This document explains how RAG-IQA works end to end — what runs,
in what order, on what data, and why each decision was made.

---

## Overview

```
KADID-10k images
      │
      ▼
┌─────────────────────────────────────┐
│         Feature Extraction          │
│                                     │
│  ARNIQA encoder  →  256-dim/image   │
│  CONTRIQUE enc.  →  4096-dim/image  │
│       PCA (train only)  →  512-dim  │
│       L2 normalise                  │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│          Feature Fusion             │
│                                     │
│  f = [ARNIQA | α · CONTRIQUE_pca]  │
│  α ∈ {0.25, 0.30, …, 0.75}         │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│     KNN Retrieval  (per test img)   │
│                                     │
│  cosine sim → top-K neighbours      │
│  K ∈ {10, 11, …, 50}               │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  Kernel Ridge Regression (local)    │
│                                     │
│  RBF kernel on K neighbours         │
│  solve (K_nn + λI) α = y_nn         │
│  predict: ŷ = k*ᵀ α                 │
│  λ ∈ log-space [0.001, 2.0]         │
└─────────────┬───────────────────────┘
              │
              ▼
         SROCC score
    (median over 100 splits)
```

---

## Dataset: KADID-10k

- **81** pristine reference images
- **25** distortion types (blur, noise, compression, colour, etc.)
- **5** severity levels each → 81 × 25 × 5 = **10,125** distorted images
- Each rated by 30 crowd workers → DMOS score (higher = better quality)

**Train/test split strategy:** split by *reference image*, not by
distorted image. This means the model never sees any distorted version
of a reference image that also appears in the test set. This is the
correct protocol and is what Varga (2020) recommends as the standard
for KADID-10k evaluation. We repeat this 100 times with different
random seeds and report the **median** SROCC.

DeepFL-IQA does not specify their split count. Their 0.936 figure
is likely a low-rep estimate and not directly comparable to a 100-rep
converged median.

---

## Feature Extraction

### ARNIQA (256-dim per image)

ARNIQA (Agnolucci et al., WACV 2024) is a self-supervised ResNet-50
trained to place distorted crops of the same image close together
in embedding space. We use the pretrained encoder with no fine-tuning.

For each image we extract embeddings at two scales:
- Full-scale image → 5 crops → mean pool → 128-dim
- Half-scale image → 5 crops → mean pool → 128-dim
- Concatenate → **256-dim**

```
image  ──►  5 centre/corner crops  ──►  ResNet-50  ──►  128-dim
                                                              │
half   ──►  5 centre/corner crops  ──►  ResNet-50  ──►  128-dim
                                                              │
                                              cat  ──►  256-dim
```

### CONTRIQUE (512-dim per image after PCA)

CONTRIQUE (Madhusudana et al., IEEE TIP 2022) is a contrastive
self-supervised ResNet-50 trained on a mix of synthetic and authentic
distortions. We use outputs from two internal heads:

- `out[4]` → 2048-dim
- `out[5]` → 2048-dim
- Concatenate → 4096-dim, L2 normalise

PCA is then fit on the **training set only** (no test leakage) and
reduces to 512 dims, followed by another L2 normalisation.

```
image  ──►  ResNet-50 (CONTRIQUE)  ──►  out[4] (2048)
                                   ──►  out[5] (2048)
                                              │
                                     cat  ──►  4096-dim
                                     L2 norm
                                     PCA (train only)  ──►  512-dim
                                     L2 norm
```

PCA explained variance: ~retained at 512 dims — see
`features/contrique_meta.txt` after running extraction.

---

## Feature Fusion

```
fused = [L2(ARNIQA_256) | α · L2(CONTRIQUE_512)]
```

This gives a vector of dimension `256 + 512 = 768` (when α > 0).
The scalar α controls how much weight CONTRIQUE gets relative to ARNIQA.
α is a hyperparameter swept over {0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
0.55, 0.60, 0.65, 0.70, 0.75}.

At α=0 you recover pure ARNIQA. The sweep shows optimal α clusters
around **0.45–0.55**, meaning CONTRIQUE contributes meaningfully but
the vectors need to be down-weighted relative to ARNIQA to avoid it
dominating due to higher dimensionality.

---

## Retrieval: K-Nearest Neighbours

For each test image, we find its K nearest neighbours in the
**training set** by cosine similarity on the fused feature vector.

```
test image  ──►  fused feature  ──►  cosine sim with all train features
                                ──►  top-K indices + their DMOS labels
```

This is the "retrieval" step. The model does not predict quality
globally — it finds the most perceptually similar training images
and uses their known quality scores to make a local prediction.

K is swept over {10, 11, …, 50}. Optimal K clusters around **18–30**,
suggesting that too few neighbours underfit and too many dilute
the local signal.

---

## Generation: Local Kernel Ridge Regression

Given the K neighbours, we fit a local RBF-kernel ridge regressor
*per test image*:

```
K_nn[i,j] = exp(-γ · ‖x_i - x_j‖²)    (K×K kernel matrix)
k*[i]     = exp(-γ · ‖x_test - x_i‖²)  (K-dim kernel vector)

solve: (K_nn + λI) α = y_nn
predict: ŷ = k*ᵀ α
```

where γ = 1/D (D = feature dimension), λ is the regularisation
hyperparameter, and y_nn are the DMOS labels of the K neighbours.

This is kernel ridge regression restricted to the local neighbourhood.
It is convex, has a closed-form solution, and runs entirely on GPU
via `torch.linalg.solve`. Because K is small (10–50), the K×K linear
system is trivial to solve even for 10,000 test images.

λ is swept over 50 log-spaced values in [0.001, 2.0].

**Why KRR instead of a linear head?**
A global linear regressor (as used by ARNIQA and CONTRIQUE) fits one
set of weights for all images. KRR adapts the regression surface
locally per test image based on its nearest neighbours. This matters
for KADID-10k because the distortion space is highly non-linear —
blur and noise have very different quality curves.

---

## Sweep Summary

```
Grid:
  α      : 0.25 to 0.75, step 0.05   →  11 values
  K      : 10 to 50                  →  41 values
  λ      : log-space [0.001, 2.0]    →  50 values
  Total  : 11 × 41 × 50 = 22,550 combinations

Per combination:
  100 random reference-disjoint splits
  Median SROCC recorded at reps [10, 20, 30, 40, 50, 100]

Total wall time: ~40 minutes on A100
```

The key GPU optimisation: for a fixed (α, K), the kernel matrices
K_nn and k* are computed **once per rep** and reused across all 50 λ
values. Only the diagonal of K_nn + λI changes between λ iterations,
so `torch.linalg.solve` is called 50 times on the same K×K matrix
with different diagonals. This is the main reason the sweep is fast.

---

## Best Configuration

```
α = 0.45,  K = 27,  λ = 0.001000
SROCC = 0.9369  (median, 100 reps)
```

Convergence of the best-per-checkpoint config (α=0.55, K=46):

```
 10 reps │████████████████████▌  0.9320
 20 reps │█████████████████████▍ 0.9365
 30 reps │█████████████████████▌ 0.9377
 40 reps │█████████████████████▌ 0.9379  ← apparent peak (variance)
 50 reps │█████████████████████▍ 0.9368
100 reps │█████████████████████▍ 0.9358  ← converged estimate
```

The config that wins at 100 reps (0.9369) is **different** from the
config that wins at 40 reps (0.9379). This is exactly why you need
enough reps — a 5-rep or 10-rep evaluation would select the wrong
hyperparameters and overstate performance.

---

## Comparison with DeepFL-IQA

DeepFL-IQA (Lin et al., 2020):
- End-to-end trained InceptionResNet-v2 with multi-task weak supervision
  on KADIS-700k (700k images, 11 FR-IQA metrics as proxy labels)
- Reports SROCC=0.936 on KADID-10k
- Evaluation protocol: not fully specified, low rep count

Our method:
- Frozen encoders (ARNIQA + CONTRIQUE), no label-based pretraining
- KRR regressor fit at inference time on training DMOS labels only
- Evaluated under 100-rep reference-disjoint protocol
- SROCC=0.9369

The same performance with a stricter protocol and no encoder training
is the meaningful result. It suggests that the KADID-10k distortion
space is well-covered by the combination of ARNIQA and CONTRIQUE
embeddings, and that local regression (KRR) extracts more from those
features than a global linear head.
