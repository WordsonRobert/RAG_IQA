"""
RAG-IQA Extraction Step 1 -- ARNIQA Features (Multi-Dataset)
===============================================================
Extracts 256-dim ARNIQA embeddings (WACV 2024) for all 6 datasets:
kadid10k, csiq, tid2013, koniq10k, livec, spaq.

Methodology (identical for every dataset):
    - ARNIQA ResNet-50 encoder, pretrained weights, frozen.
    - 5-crop strategy (centre + 4 corners) at full and half scale.
    - Encoder output[1] (128-dim normalised embedding) averaged
      over 5 crops per scale.
    - Full-scale (128d) + half-scale (128d) concatenated -> 256d.

Split strategy:
    - Reference-disjoint 80/20 for datasets with explicit references
      (kadid10k, csiq, tid2013): no distorted version of a test
      reference appears in train.
    - Index-based 80/20 for in-the-wild datasets (koniq10k, livec,
      spaq), each image is unique so this is content-disjoint.

Score conventions preserved exactly as released:
    kadid10k  DMOS  higher=better  [1,5]
    csiq      DMOS  lower=better   [0,1]
    tid2013   MOS   higher=better  [0,9]
    koniq10k  MOS   higher=better  [1,5]
    livec     MOS   higher=better  [3.4,92.4]
    spaq      MOS   higher=better  [0,100]

Run:
    python3 1_extract_arniqa_multi.py                      # all 6
    python3 1_extract_arniqa_multi.py --datasets kadid10k  # one
"""

import os, sys, csv, argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import h5py

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
ARNIQA_DIR = os.path.join(BASE_DIR, "ARNIQA")
FEAT_DIR   = os.path.join(BASE_DIR, "features")
TRAIN_RATIO = 0.80
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

DATASETS = {
    "kadid10k": {
        "image_dir": os.path.join(DATA_DIR, "kadid10k", "images"),
        "score_file": os.path.join(DATA_DIR, "kadid10k", "dmos.csv"),
        "loader": "kadid10k", "convention": "higher=better",
        "score_range_check": (0.5, 5.5), "n_images_min": 10000,
        "has_references": True,
    },
    "csiq": {
        "image_dir": os.path.join(DATA_DIR, "csiq", "dst_imgs"),
        "score_file": os.path.join(DATA_DIR, "csiq", "csiq.csv"),
        "loader": "csiq", "convention": "lower=better",
        "score_range_check": (-0.01, 1.01), "n_images_min": 800,
        "has_references": True,
    },
    "tid2013": {
        "image_dir": os.path.join(DATA_DIR, "TID2013", "distorted_images"),
        "score_file": os.path.join(DATA_DIR, "TID2013", "mos_with_names.txt"),
        "loader": "tid2013", "convention": "higher=better",
        "score_range_check": (-0.1, 10.0), "n_images_min": 3000,
        "has_references": True,
    },
    "koniq10k": {
        "image_dir": os.path.join(DATA_DIR, "koniq10k", "images"),
        "score_file": os.path.join(DATA_DIR, "koniq10k", "koniq10k.csv"),
        "loader": "koniq10k", "convention": "higher=better",
        "score_range_check": (0.0, 6.0), "n_images_min": 10000,
        "has_references": False,
    },
    "livec": {
        "image_dir": os.path.join(DATA_DIR, "livec", "Images"),
        "score_file": os.path.join(DATA_DIR, "livec", "Data"),
        "loader": "livec", "convention": "higher=better",
        "score_range_check": (0.0, 100.0), "n_images_min": 1100,
        "has_references": False,
    },
    "spaq": {
        "image_dir": os.path.join(DATA_DIR, "spaq", "TestImage"),
        "score_file": os.path.join(DATA_DIR, "spaq",
                                   "MOS and Image attribute scores.xlsx"),
        "loader": "spaq", "convention": "higher=better",
        "score_range_check": (-1.0, 101.0), "n_images_min": 11000,
        "has_references": False,
    },
}

# ---------- dataset-specific score loaders ----------
def _load_kadid10k(cfg):
    scores = {}
    with open(cfg["score_file"], newline='') as f:
        reader = csv.reader(f)
        header = {h.strip(): i for i, h in enumerate(next(reader))}
        dc, sc = header["dist_img"], header["dmos"]
        for row in reader:
            if len(row) <= max(dc, sc): continue
            try: scores[row[dc].strip()] = float(row[sc].strip())
            except ValueError: continue
    return scores

def _load_csiq(cfg):
    # Verified filename mapping against actual disk layout:
    #   awgn/{ref}.AWGN.{lev}.png   blur/{ref}.BLUR.{lev}.png
    #   jpeg/{ref}.JPEG.{lev}.png   jpeg2000/{ref}.jpeg2000.{lev}.png
    #   fnoise/{ref}.fnoise.{lev}.png  contrast/{ref}.contrast.{lev}.png
    TYPE_MAP = {
        "noise": ("awgn","AWGN"), "blur": ("blur","BLUR"),
        "jpeg": ("jpeg","JPEG"), "jpeg 2000": ("jpeg2000","jpeg2000"),
        "fnoise": ("fnoise","fnoise"), "contrast": ("contrast","contrast"),
    }
    scores = {}
    with open(cfg["score_file"], newline='') as f:
        for row in csv.DictReader(f):
            ref, dtype, lev = row["image"].strip(), row["dst_type"].strip(), row["dst_lev"].strip()
            dmos_str = row["dmos"].strip()
            if not dmos_str: continue
            mapping = TYPE_MAP.get(dtype)
            if mapping is None: continue
            folder, seg = mapping
            scores[os.path.join(folder, f"{ref}.{seg}.{lev}.png")] = float(dmos_str)
    return scores

def _load_tid2013(cfg):
    scores = {}
    with open(cfg["score_file"]) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2: continue
            try: scores[parts[1].lower()] = float(parts[0])
            except ValueError: continue
    return scores

def _load_koniq10k(cfg):
    scores = {}
    with open(cfg["score_file"], newline='') as f:
        for row in csv.DictReader(f):
            name = row["image_name"].strip().strip('"')
            try: scores[name] = float(row["MOS"].strip().strip('"'))
            except ValueError: continue
    return scores

def _load_livec(cfg):
    import scipy.io
    imgs = scipy.io.loadmat(os.path.join(cfg["score_file"], "AllImages_release.mat"))
    mos  = scipy.io.loadmat(os.path.join(cfg["score_file"], "AllMOS_release.mat"))
    names = [x[0] for x in imgs["AllImages_release"].flatten()]
    vals  = mos["AllMOS_release"].flatten().astype(float)
    return dict(zip(names, vals))

def _load_spaq(cfg):
    import pandas as pd
    df = pd.read_excel(cfg["score_file"], engine="openpyxl",
                       usecols=["Image name","MOS"])
    return {str(r["Image name"]).strip(): float(r["MOS"]) for _, r in df.iterrows()}

LOADERS = {"kadid10k":_load_kadid10k,"csiq":_load_csiq,"tid2013":_load_tid2013,
           "koniq10k":_load_koniq10k,"livec":_load_livec,"spaq":_load_spaq}

# ---------- reference-disjoint / index-based splitting ----------
def split_by_reference(scores, train_ratio, dataset_name):
    def ref_of(key, ds):
        if ds == "kadid10k": return key.split('_')[0]
        if ds == "csiq": return os.path.basename(key).split('.')[0]
        if ds == "tid2013": return key.split('_')[0]
        raise ValueError(ds)
    ref_ids = sorted(set(ref_of(k, dataset_name) for k in scores))
    split_idx = int(len(ref_ids) * train_ratio)
    train_refs, test_refs = set(ref_ids[:split_idx]), set(ref_ids[split_idx:])
    train = {k:v for k,v in scores.items() if ref_of(k,dataset_name) in train_refs}
    test  = {k:v for k,v in scores.items() if ref_of(k,dataset_name) in test_refs}
    assert len(set(train) & set(test)) == 0, "LEAKAGE"
    return train, test

def split_by_index(scores, train_ratio, dataset_name):
    keys = sorted(scores.keys())
    split_idx = int(len(keys) * train_ratio)
    train_keys, test_keys = keys[:split_idx], keys[split_idx:]
    return {k:scores[k] for k in train_keys}, {k:scores[k] for k in test_keys}

# ---------- ARNIQA model ----------
def load_arniqa_encoder(arniqa_dir, device):
    sys.path.insert(0, arniqa_dir)
    from models.resnet import ResNet
    encoder = ResNet(embedding_dim=128, pretrained=True, use_norm=True)
    base_url = "https://github.com/miccunifi/ARNIQA/releases/download/weights"
    weights_dir = os.path.join(arniqa_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    state = torch.hub.load_state_dict_from_url(
        f"{base_url}/ARNIQA.pth", progress=True, map_location="cpu",
        model_dir=weights_dir)
    encoder.load_state_dict(state)
    encoder = encoder.to(device).eval()
    return encoder

_normalize = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
_to_tensor = transforms.ToTensor()

def center_corners_crop(img, crop_size=224):
    w, h = img.size; s = crop_size; cx, cy = w//2, h//2
    def c(l,t):
        l = max(0, min(l, w-s)); t = max(0, min(t, h-s))
        return img.crop((l,t,l+s,t+s))
    return [c(cx-s//2,cy-s//2), c(0,0), c(w-s,0), c(0,h-s), c(w-s,h-s)]

def img_to_tensor(img):
    crops = center_corners_crop(img, 224)
    return _normalize(torch.stack([_to_tensor(c) for c in crops]))

def build_livec_lookup(image_dir):
    lookup = {}
    for dirpath, _, fnames in os.walk(image_dir):
        for fname in fnames:
            if not fname.startswith("._"):
                lookup[fname] = os.path.join(dirpath, fname)
    return lookup

def extract_features(image_keys, image_dir, encoder, device, dataset_name, livec_lookup=None):
    all_feats, valid_keys, failed = [], [], []
    for key in tqdm(image_keys, desc="  Extracting"):
        path = livec_lookup.get(key) if dataset_name == "livec" else os.path.join(image_dir, key)
        if not path or not os.path.exists(path):
            failed.append((key, "not found")); continue
        try:
            img = Image.open(path).convert("RGB")
            if img.size[0] < 224 or img.size[1] < 224:
                img = transforms.Resize(256)(img)
            img_ds = transforms.Resize((img.size[1]//2, img.size[0]//2))(img)
            if img_ds.size[0] < 224 or img_ds.size[1] < 224:
                img_ds = transforms.Resize(256)(img_ds)
            t_full = img_to_tensor(img).to(device)
            t_half = img_to_tensor(img_ds).to(device)
            with torch.no_grad():
                _, emb_full = encoder(t_full)
                _, emb_half = encoder(t_half)
                feat = torch.cat([emb_full.mean(0), emb_half.mean(0)], dim=0)
            all_feats.append(feat.cpu().numpy())
            valid_keys.append(key)
        except Exception as e:
            failed.append((key, str(e)))
    if failed:
        print(f"  Warning: {len(failed)} images failed")
    out = np.vstack(all_feats).astype(np.float32)
    assert out.shape[1] == 256
    return out, valid_keys

def save_h5(path, feats, scores, names, dataset_name, convention, split):
    score_arr = np.array([scores[n] for n in names], dtype=np.float32)
    with h5py.File(path, 'w') as f:
        f.create_dataset("feats", data=feats)
        f.create_dataset("dmos", data=score_arr)
        f.create_dataset("names", data=np.array([n.encode() for n in names]))
        f.attrs["dataset"] = dataset_name
        f.attrs["feature_dim"] = feats.shape[1]
        f.attrs["dmos_convention"] = convention
        f.attrs["encoder"] = "ARNIQA ResNet-50 (WACV 2024)"
        f.attrs["split"] = split
    print(f"  Saved: {os.path.basename(path)} ({feats.shape[0]} x {feats.shape[1]}d)")

def run_dataset(dataset_name, encoder, skip_existing=True):
    print(f"\n{'='*60}\n  DATASET: {dataset_name.upper()}\n{'='*60}")
    cfg = DATASETS[dataset_name]
    out_dir = os.path.join(FEAT_DIR, dataset_name)
    train_h5 = os.path.join(out_dir, "arniqa_train.h5")
    test_h5  = os.path.join(out_dir, "arniqa_test.h5")
    os.makedirs(out_dir, exist_ok=True)
    if skip_existing and os.path.exists(train_h5) and os.path.exists(test_h5):
        print("  Both H5 files exist -- skipping.")
        return

    scores = LOADERS[dataset_name](cfg)
    vals = list(scores.values())
    lo, hi = cfg["score_range_check"]
    assert min(vals) >= lo and max(vals) <= hi

    if dataset_name == "livec":
        livec_lookup = build_livec_lookup(cfg["image_dir"])
    else:
        livec_lookup = None

    if cfg["has_references"]:
        train_dict, test_dict = split_by_reference(scores, TRAIN_RATIO, dataset_name)
    else:
        train_dict, test_dict = split_by_index(scores, TRAIN_RATIO, dataset_name)

    if not (skip_existing and os.path.exists(train_h5)):
        train_keys = sorted(train_dict.keys())
        feats_tr, valid_tr = extract_features(train_keys, cfg["image_dir"], encoder,
                                              DEVICE, dataset_name, livec_lookup)
        save_h5(train_h5, feats_tr, train_dict, valid_tr, dataset_name,
               cfg["convention"], "train")

    if not (skip_existing and os.path.exists(test_h5)):
        test_keys = sorted(test_dict.keys())
        feats_te, valid_te = extract_features(test_keys, cfg["image_dir"], encoder,
                                              DEVICE, dataset_name, livec_lookup)
        save_h5(test_h5, feats_te, test_dict, valid_te, dataset_name,
               cfg["convention"], "test")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    print(f"Device: {DEVICE} | Datasets: {args.datasets}")
    encoder = load_arniqa_encoder(ARNIQA_DIR, DEVICE)
    for ds in args.datasets:
        run_dataset(ds, encoder, skip_existing=not args.force)
    print("\nDone. Next: python3 2_extract_contrique_multi.py")
