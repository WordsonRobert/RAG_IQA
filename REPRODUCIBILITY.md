# Reproducing the Results

This document explains exactly how to reproduce SROCC=0.9369 on KADID-10k.

---

## Environment

Tested on:
- Google Colab with A100 GPU (40 GB VRAM)
- Python 3.10
- CUDA 11.8

The sweep also runs on T4/V100 (will be slower, same results).
CPU-only is not recommended for the full sweep (estimated >10 hours).

```bash
pip install -r requirements.txt
```

External repos cloned at runtime by `setup.py`:
- https://github.com/miccunifi/ARNIQA
- https://github.com/pavancm/CONTRIQUE

---

## Step-by-step

### 1. Data

Download KADID-10k from http://database.mmsp-kn.de/kadid-10k-database.html

Place files at:
```
MyDrive/RAG_krr_iiit/data/kadid10k/images/   ← 10,125 .png files
MyDrive/RAG_krr_iiit/data/kadid10k/dmos.csv
```

### 2. Setup (run once per Colab session)

```python
from scripts.mount import mount_drive, get_cfg
mount_drive()
cfg = get_cfg()

import scripts.setup as setup
setup.install_dependencies()
setup.clone_repo('https://github.com/miccunifi/ARNIQA.git', cfg['arniqa_dir'], 'ARNIQA')
setup.clone_repo('https://github.com/pavancm/CONTRIQUE.git', cfg['contrique_dir'], 'CONTRIQUE')
setup.download_contrique_checkpoint(cfg['contrique_ckpt'])
```

Or: `!python scripts/setup.py`

### 3. Feature extraction (~30 min on A100)

```bash
python scripts/feature_extraction.py
```

Outputs written to `MyDrive/RAG_krr_iiit/features/`:
- `arniqa_train.h5`, `arniqa_test.h5`
- `contrique_train.h5`, `contrique_test.h5`
- `contrique_pca.pkl`, `contrique_meta.txt`

Feature extraction is skipped if .h5 files already exist.

### 4. Hyperparameter sweep (~40 min on A100)

```bash
python scripts/sweep.py
```

Outputs written to `MyDrive/RAG_krr_iiit/results/`:
- `exhaustive_all_results.h5`   ← full 22,550 × 6 median matrix
- `exhaustive_ranked_results.txt`
- `exhaustive_summary.txt`

### 5. Error analysis

```bash
python scripts/error_analysis.py
```

Outputs:
- Per-distortion SROCC table (stdout)
- Rep convergence table (stdout)
- `results/protocol_note.txt`

---

## Expected output (exhaustive_summary.txt)

```
BEST OVERALL:
  alpha=0.55 K=46 lam=0.001593
  SROCC=0.9379 (at 40 reps)

Best config at each checkpoint:
  100 reps: SROCC=0.9369 alpha=0.45 K=27 lam=0.001000
```

The 100-rep result is the number we report. The 40-rep peak
is a variance artefact from insufficient reps.

---

## Randomness

Splits are generated with `np.random.RandomState(r)` for r in 0..99.
This is fully deterministic — given the same features, the sweep
produces identical results.

Feature extraction uses pretrained frozen encoders (no training
randomness). PCA uses `random_state=42`.

---

## Known issues

- CONTRIQUE checkpoint download requires the UTBox link to be active.
  If it goes down, the checkpoint can be found via the official
  CONTRIQUE repo: https://github.com/pavancm/CONTRIQUE
- ARNIQA weights are hosted on GitHub releases and may change URL
  in future versions. Pin to the commit used here if needed.
- If you see a name alignment assertion error, delete all .h5 files
  and re-run feature extraction from scratch.
