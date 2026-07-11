"""
RAG-IQA Extraction Step 3 -- DINOv2 Features (Multi-Dataset)
===============================================================
Extracts 1024-dim DINOv2 ViT-L/14 CLS token embeddings (Meta 2023)
for all 6 datasets. Frozen, no fine-tuning. Split loaded from
arniqa_{train,test}.h5 -- guarantees identical split, zero leakage.

Preprocessing: resize shortest side to 256, centre-crop 224x224,
ImageNet normalisation, single-crop. L2-normalised, no PCA.

Run AFTER 1_extract_arniqa_multi.py:
    python3 3_extract_dinov2_multi.py
"""

import os, argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import h5py

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
FEAT_DIR  = os.path.join(BASE_DIR, "features")
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64

ALL_DATASETS = ["kadid10k","csiq","tid2013","koniq10k","livec","spaq"]
IMAGE_DIRS = {
    "kadid10k": os.path.join(DATA_DIR, "kadid10k", "images"),
    "csiq":     os.path.join(DATA_DIR, "csiq", "dst_imgs"),
    "tid2013":  os.path.join(DATA_DIR, "TID2013", "distorted_images"),
    "koniq10k": os.path.join(DATA_DIR, "koniq10k", "images"),
    "livec":    os.path.join(DATA_DIR, "livec", "Images"),
    "spaq":     os.path.join(DATA_DIR, "spaq", "TestImage"),
}
RECURSIVE_DATASETS = {"livec"}

_dinov2_tf = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def load_dinov2(device):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=True)
    model = model.to(device).eval()
    return model

def build_livec_lookup(image_dir):
    lookup = {}
    for dirpath, _, fnames in os.walk(image_dir):
        for fname in fnames:
            if not fname.startswith("._"):
                lookup[fname] = os.path.join(dirpath, fname)
    return lookup

def load_arniqa_split(feat_dir, dataset_name, split):
    path = os.path.join(feat_dir, dataset_name, f"arniqa_{split}.h5")
    with h5py.File(path, "r") as f:
        names = [n.decode() for n in f["names"][:]]
        dmos  = f["dmos"][:].astype(np.float32)
        convention = f.attrs.get("dmos_convention", "unknown")
    return names, dmos, convention

def save_h5(path, feats, dmos, names, dataset_name, convention, split):
    with h5py.File(path, "w") as f:
        f.create_dataset("feats", data=feats)
        f.create_dataset("dmos", data=dmos)
        f.create_dataset("names", data=np.array([n.encode() for n in names]))
        f.attrs["dataset"] = dataset_name
        f.attrs["feature_dim"] = feats.shape[1]
        f.attrs["dmos_convention"] = convention
        f.attrs["encoder"] = "DINOv2 ViT-L/14 (2023)"
        f.attrs["split"] = split
    print(f"  Saved: {os.path.basename(path)} ({feats.shape[0]} x {feats.shape[1]}d)")

def extract_features(image_keys, image_dir, model, device, dataset_name,
                     batch_size, livec_lookup=None):
    all_feats, valid_keys, failed = [], [], []
    is_recursive = dataset_name in RECURSIVE_DATASETS

    for start in tqdm(range(0, len(image_keys), batch_size), desc="  Extracting"):
        batch = image_keys[start:start+batch_size]
        tensors, loaded = [], []
        for key in batch:
            path = (livec_lookup.get(key) if is_recursive and livec_lookup
                    else os.path.join(image_dir, key))
            if not path or not os.path.exists(path):
                failed.append((key, "not found")); continue
            try:
                img = Image.open(path).convert("RGB")
                tensors.append(_dinov2_tf(img)); loaded.append(key)
            except Exception as e:
                failed.append((key, str(e)))
        if not loaded: continue

        tensor = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = model(tensor)
            feats = F.normalize(feats, dim=-1).float()
        all_feats.append(feats.cpu().numpy())
        valid_keys.extend(loaded)

    if failed:
        print(f"  Warning: {len(failed)} images failed")
    out = np.vstack(all_feats).astype(np.float32)
    assert out.shape[1] == 1024
    return out, valid_keys

def run_dataset(dataset_name, model, skip_existing=True):
    print(f"\n{'='*60}\n  DATASET: {dataset_name.upper()}\n{'='*60}")
    image_dir = IMAGE_DIRS[dataset_name]
    out_dir   = os.path.join(FEAT_DIR, dataset_name)
    train_h5  = os.path.join(out_dir, "dinov2_train.h5")
    test_h5   = os.path.join(out_dir, "dinov2_test.h5")
    os.makedirs(out_dir, exist_ok=True)

    if skip_existing and os.path.exists(train_h5) and os.path.exists(test_h5):
        print("  Both H5 files exist -- skipping."); return

    train_names, y_train, convention = load_arniqa_split(FEAT_DIR, dataset_name, "train")
    test_names,  y_test,  _          = load_arniqa_split(FEAT_DIR, dataset_name, "test")

    livec_lookup = build_livec_lookup(image_dir) if dataset_name in RECURSIVE_DATASETS else None

    if not (skip_existing and os.path.exists(train_h5)):
        feats_tr, valid_tr = extract_features(train_names, image_dir, model, DEVICE,
                                              dataset_name, BATCH_SIZE, livec_lookup)
        name_dmos = dict(zip(train_names, y_train))
        y_tr = np.array([name_dmos[n] for n in valid_tr], dtype=np.float32)
        save_h5(train_h5, feats_tr, y_tr, valid_tr, dataset_name, convention, "train")

    if not (skip_existing and os.path.exists(test_h5)):
        feats_te, valid_te = extract_features(test_names, image_dir, model, DEVICE,
                                              dataset_name, BATCH_SIZE, livec_lookup)
        name_dmos = dict(zip(test_names, y_test))
        y_te = np.array([name_dmos[n] for n in valid_te], dtype=np.float32)
        save_h5(test_h5, feats_te, y_te, valid_te, dataset_name, convention, "test")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    BATCH_SIZE = args.batch_size

    print(f"Device: {DEVICE} | Datasets: {args.datasets}")
    model = load_dinov2(DEVICE)
    for ds in args.datasets:
        run_dataset(ds, model, skip_existing=not args.force)
    print("\nDone. Next: python3 4_extract_clip_multi.py")
