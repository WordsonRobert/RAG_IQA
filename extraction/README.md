# Extraction

Extracts 5 frozen encoder feature sets for all 6 datasets. Each
script is dataset-agnostic and iterates over all 6 datasets by
default, or a subset via `--datasets`.

## Scripts (run in order)

1. `1_extract_arniqa_multi.py` — ARNIQA ResNet-50, 256d. Also
   establishes the reference-disjoint / index-based 80/20 train-test
   split that every subsequent encoder reuses (loaded by image name
   from the saved H5 files), guaranteeing zero leakage across
   encoders.
2. `2_extract_contrique_multi.py` — CONTRIQUE ResNet-50, 4096d raw →
   PCA(512) fit on train only → 512d.
3. `3_extract_dinov2_multi.py` — DINOv2 ViT-L/14 CLS token, 1024d.
4. `4_extract_clip_multi.py` — CLIP ViT-L/14 image embedding, 768d.
5. `5_extract_mae_multi.py` — MAE ViT-L/16 CLS token (pure
   reconstruction pretraining, not fine-tuned), 1024d.

## Output

Each script writes `{encoder}_train.h5` / `{encoder}_test.h5` per
dataset under `features/{dataset}/`, containing `feats`, `dmos`,
`names` datasets and metadata attributes (`dmos_convention`,
`encoder`, `split`).

## Score conventions (preserved exactly as released, not flipped)

| Dataset | Score | Direction | Range |
|---------|-------|-----------|-------|
| KADID-10k | DMOS | higher = better | [1, 5] |
| CSIQ | DMOS | lower = better | [0, 1] |
| TID2013 | MOS | higher = better | [0, 9] |
| KonIQ-10k | MOS | higher = better | [1, 5] |
| LIVEC | MOS | higher = better | [3.4, 92.4] |
| SPAQ | MOS | higher = better | [0, 100] |

## Run

```bash
python3 1_extract_arniqa_multi.py        # all 6 datasets
python3 2_extract_contrique_multi.py
python3 3_extract_dinov2_multi.py --use_timm   # if using MAE repo skip this flag
python3 4_extract_clip_multi.py
python3 5_extract_mae_multi.py --use_timm
```

Dependencies: `torch torchvision h5py numpy pillow tqdm scipy
scikit-learn openpyxl pandas`. CLIP requires
`pip install git+https://github.com/openai/CLIP.git`. MAE via timm
requires `pip install timm`.
