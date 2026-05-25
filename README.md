# RAG-IQA: Retrieval-Augmented No-Reference Image Quality Assessment

No-reference IQA using fused SSL features (ARNIQA + CONTRIQUE) with
K-Nearest-Neighbour Kernel Ridge Regression, evaluated under a rigorous
100-rep convergence protocol on KADID-10k.

---

## Results on KADID-10k

All numbers are **median SROCC over 100 reference-disjoint random splits**
(80/10/10 train/val/test by reference image, seeds 0–99).

| Method | SROCC | Protocol | Reps |
|---|---|---|---|
| **RAG-IQA (ours)** | **0.9369** | 100-rep, ref-disjoint | 100 |
| DeepFL-IQA (Lin et al., 2020) | 0.9360 | not specified | ~5 |
| CONTRIQUE (Madhusudana et al., 2022) | 0.9340 | 100-rep, ref-disjoint† | 100 |
| ARNIQA (Agnolucci et al., 2024) | 0.9080 | 100-rep, ref-disjoint† | 100 |

† Re-evaluated by us under the same protocol as our method.

Our best configuration: **α=0.45, K=27, λ=0.001000**
(see `scripts/sweep.py` and `docs/METHODOLOGY.md` for what these mean).

Convergence trajectory of the best overall config (α=0.55, K=46, λ=0.001593):

| Reps | SROCC |
|---|---|
| 10 | 0.9320 |
| 20 | 0.9365 |
| 30 | 0.9377 |
| 40 | 0.9379 |
| 50 | 0.9368 |
| 100 | 0.9358 |

The 40-rep peak is a variance artefact. The 100-rep median is the
converged estimate and the number we report.

---

## Why this matters

DeepFL-IQA is trained end-to-end with weak supervision on KADIS-700k and
reports 0.936 on KADID-10k under an unspecified low-rep evaluation.
Our method uses **frozen SSL encoders** (no fine-tuning, no label-based
pretraining) and reaches the same performance under a strictly more
reliable protocol. The fusion of ARNIQA and CONTRIQUE features via KRR
adds +0.003 SROCC over the best single component.

The contribution is not a new encoder. It is:
1. A principled feature fusion strategy for IQA
2. A retrieval framing that makes quality prediction interpretable
3. A rigorous evaluation that prior work skipped

---

## Dataset

[KADID-10k](http://database.mmsp-kn.de/kadid-10k-database.html) —
10,125 distorted images, 81 pristine references, 25 distortion types,
5 severity levels, each rated by 30 crowd workers.

Expected directory layout on Google Drive:

```
MyDrive/RAG_krr_iiit/
├── data/kadid10k/
│   ├── images/          # 10,125 .png files
│   └── dmos.csv
├── features/            # written by feature extraction
└── results/             # written by sweep
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Clone model repos (run once)
python scripts/setup.py

# 3. Extract features (Cell 2 logic)
python scripts/feature_extraction.py

# 4. Run the hyperparameter sweep
python scripts/sweep.py

# 5. Analyse results
python scripts/error_analysis.py
```

For Colab: paste each script into a cell in order, or run
`!python scripts/<name>.py` after mounting Drive.

---

## Repository layout

```
.
├── README.md                  # this file
├── requirements.txt
├── docs/
│   └── METHODOLOGY.md         # how it works, with diagrams
└── scripts/
    ├── setup.py               # clone repos, download weights
    ├── mount.py               # Drive mount + path config
    ├── feature_extraction.py  # ARNIQA + CONTRIQUE → .h5
    ├── retrieval.py           # KNN lookup, kernel computation
    ├── sweep.py               # exhaustive KRR grid search
    ├── parallelisation.py     # notes + batched GPU utilities
    └── error_analysis.py      # per-distortion breakdown, protocol notes
```

---

## Citation

If you use this code or the evaluation protocol, please cite:

```
@misc{ragiqa2025,
  title   = {RAG-IQA: Retrieval-Augmented No-Reference Image Quality Assessment},
  author  = {[authors]},
  year    = {2025},
  note    = {IIIT Design and Manufacturing Kancheepuram}
}
```

Also cite the models this builds on:

- ARNIQA: Agnolucci et al., WACV 2024
- CONTRIQUE: Madhusudana et al., IEEE TIP 2022
- DeepFL-IQA: Lin et al., IEEE TMM 2022
- KADID-10k: Lin et al., QoMEX 2019
