"""
RAG-IQA Extraction Step 2 -- CONTRIQUE Features (Multi-Dataset)
==================================================================
Extracts 512-dim CONTRIQUE features (PCA-compressed from 4096d,
IEEE TIP 2022) for all 6 datasets, reusing the exact train/test
split produced by Step 1 (loaded from arniqa_{train,test}.h5 by
image name -- guarantees identical splits, zero leakage).

Methodology:
    - CONTRIQUE ResNet-50 encoder, frozen.
    - Full-scale (2048d) + half-scale (2048d) penultimate features
      concatenated -> 4096d raw features, L2-normalised.
    - PCA (512 components) fit on TRAIN features only per dataset.
    - L2-normalised again after PCA.

Run AFTER 1_extract_arniqa_multi.py:
    python3 2_extract_contrique_multi.py
"""

import os, sys, pickle, argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import h5py

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
CONTRIQUE_DIR = os.path.join(BASE_DIR, "CONTRIQUE")
CONTRIQUE_CKPT = os.path.join(CONTRIQUE_DIR, "models", "CONTRIQUE_checkpoint25.tar")
FEAT_DIR      = os.path.join(BASE_DIR, "features")
PCA_DIM       = 512
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE    = 32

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

def build_livec_lookup(image_dir):
    lookup = {}
    for dirpath, _, fnames in os.walk(image_dir):
        for fname in fnames:
            if not fname.startswith("._"):
                lookup[fname] = os.path.join(dirpath, fname)
    return lookup

def load_contrique(contrique_dir, ckpt_path, device):
    sys.path.insert(0, contrique_dir)
    sys.path.insert(0, os.path.join(contrique_dir, "modules"))
    from modules.CONTRIQUE_model import CONTRIQUE_model
    from modules.network import get_network
    import warnings; warnings.filterwarnings("ignore")

    encoder = get_network("resnet50", pretrained=False)
    args    = argparse.Namespace(device=torch.device(device))
    model   = CONTRIQUE_model(args, encoder, 2048)
    state   = torch.load(ckpt_path, map_location=device)
    new_state = {k.replace("module.",""): v for k,v in state.items()}
    model.load_state_dict(new_state, strict=True)
    model = model.to(device).eval()
    return model

_contrique_tf = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
])

def extract_contrique_raw(image_names, image_dir, model, device,
                          dataset_name, batch_size=32, livec_lookup=None):
    all_feats, valid_names, failed = [], [], []
    is_recursive = dataset_name in RECURSIVE_DATASETS

    for start in tqdm(range(0, len(image_names), batch_size), desc="  Extracting"):
        batch = image_names[start:start+batch_size]
        imgs, loaded = [], []
        for name in batch:
            path = (livec_lookup.get(name) if is_recursive and livec_lookup
                    else os.path.join(image_dir, name))
            if not path or not os.path.exists(path):
                failed.append((name, "not found")); continue
            try:
                img = Image.open(path).convert("RGB")
                imgs.append(_contrique_tf(img)); loaded.append(name)
            except Exception as e:
                failed.append((name, str(e)))
        if not loaded: continue

        tensor = torch.stack(imgs).to(device)
        tensor_half = torch.nn.functional.interpolate(
            tensor, scale_factor=0.5, mode='bilinear', align_corners=False)
        with torch.no_grad():
            outputs = model(tensor, tensor_half)
            feat, feat_half = outputs[4], outputs[5]
            feats = torch.cat([feat, feat_half], dim=1).float()
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        all_feats.append(feats.cpu().numpy())
        valid_names.extend(loaded)

    if failed:
        print(f"  Warning: {len(failed)} images failed")
    out = np.vstack(all_feats).astype(np.float32)
    return out, valid_names

def load_h5_names_and_dmos(h5_path):
    with h5py.File(h5_path, 'r') as f:
        names = [n.decode() for n in f["names"][:]]
        dmos  = f["dmos"][:]
    return names, dmos

def save_h5(path, feats, dmos, names, dataset_name, convention, split, meta=None):
    with h5py.File(path, 'w') as f:
        f.create_dataset("feats", data=feats)
        f.create_dataset("dmos", data=np.array(dmos, dtype=np.float32))
        f.create_dataset("names", data=np.array([n.encode() for n in names]))
        f.attrs["dataset"] = dataset_name
        f.attrs["feature_dim"] = feats.shape[1]
        f.attrs["dmos_convention"] = convention
        f.attrs["encoder"] = "CONTRIQUE ResNet-50 (TIP 2022)"
        f.attrs["split"] = split
        if meta:
            for k,v in meta.items(): f.attrs[k] = str(v)
    print(f"  Saved: {os.path.basename(path)} ({feats.shape[0]} x {feats.shape[1]}d)")

def run_dataset(dataset_name, model, skip_existing=True):
    print(f"\n{'='*60}\n  DATASET: {dataset_name.upper()}\n{'='*60}")
    image_dir = IMAGE_DIRS[dataset_name]
    out_dir   = os.path.join(FEAT_DIR, dataset_name)
    train_h5  = os.path.join(out_dir, "contrique_train.h5")
    test_h5   = os.path.join(out_dir, "contrique_test.h5")
    pca_path  = os.path.join(out_dir, "contrique_pca.pkl")
    os.makedirs(out_dir, exist_ok=True)

    if skip_existing and os.path.exists(train_h5) and os.path.exists(test_h5):
        print("  Both H5 files exist -- skipping.")
        return

    arniqa_train = os.path.join(out_dir, "arniqa_train.h5")
    arniqa_test  = os.path.join(out_dir, "arniqa_test.h5")
    train_names, y_train = load_h5_names_and_dmos(arniqa_train)
    test_names,  y_test  = load_h5_names_and_dmos(arniqa_test)
    convention = "unknown"
    with h5py.File(arniqa_train) as f:
        convention = f.attrs.get("dmos_convention", "unknown")

    livec_lookup = build_livec_lookup(image_dir) if dataset_name in RECURSIVE_DATASETS else None

    if not os.path.exists(train_h5) or not os.path.exists(pca_path):
        feats_tr_raw, valid_tr = extract_contrique_raw(
            train_names, image_dir, model, DEVICE, dataset_name, BATCH_SIZE, livec_lookup)
        name_to_dmos = dict(zip(train_names, y_train))
        y_tr_aligned = np.array([name_to_dmos[n] for n in valid_tr], dtype=np.float32)

        pca = PCA(n_components=PCA_DIM, random_state=42)
        feats_tr_pca = pca.fit_transform(feats_tr_raw)
        feats_tr = normalize(feats_tr_pca, axis=1, norm='l2').astype(np.float32)
        explained_var = pca.explained_variance_ratio_.sum()

        with open(pca_path, 'wb') as pf:
            pickle.dump(pca, pf)

        save_h5(train_h5, feats_tr, y_tr_aligned, valid_tr, dataset_name,
               convention, "train", meta={"pca_explained_var": f"{explained_var:.4f}"})

    if not os.path.exists(test_h5):
        feats_te_raw, valid_te = extract_contrique_raw(
            test_names, image_dir, model, DEVICE, dataset_name, BATCH_SIZE, livec_lookup)
        name_to_dmos = dict(zip(test_names, y_test))
        y_te_aligned = np.array([name_to_dmos[n] for n in valid_te], dtype=np.float32)

        with open(pca_path, 'rb') as pf:
            pca = pickle.load(pf)
        feats_te_pca = pca.transform(feats_te_raw)
        feats_te = normalize(feats_te_pca, axis=1, norm='l2').astype(np.float32)

        save_h5(test_h5, feats_te, y_te_aligned, valid_te, dataset_name,
               convention, "test")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    print(f"Device: {DEVICE} | PCA dim: 4096 -> {PCA_DIM}")
    model = load_contrique(CONTRIQUE_DIR, CONTRIQUE_CKPT, DEVICE)
    for ds in args.datasets:
        run_dataset(ds, model, skip_existing=not args.force)
    print("\nDone. Next: python3 3_extract_dinov2_multi.py")
