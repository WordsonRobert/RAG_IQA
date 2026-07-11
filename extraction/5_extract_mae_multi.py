"""
RAG-IQA Extraction Step 5 -- MAE Features (Multi-Dataset)
============================================================
Extracts 1024-dim MAE ViT-Large/patch16 CLS token embeddings
(He et al., CVPR 2022) for all 6 datasets. ImageNet pretrained
(reconstruction pretext task), NOT fine-tuned -- a pure
reconstruction-based baseline, frozen.

Loads via timm (mae_pretrain weights) by default. Falls back
gracefully if the official MAE repo + checkpoint are present
instead (see --use_timm flag).

Run AFTER 1_extract_arniqa_multi.py:
    python3 5_extract_mae_multi.py --use_timm
"""

import os, sys, argparse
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
MAE_DIR   = os.path.join(BASE_DIR, "MAE")
MAE_CKPT  = os.environ.get("MAE_CKPT",
    os.path.join(MAE_DIR, "mae_pretrain_vit_large.pth"))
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

_mae_tf = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def load_mae_from_repo(mae_dir, ckpt_path, device):
    sys.path.insert(0, mae_dir)
    import models_mae
    model = models_mae.mae_vit_large_patch16()
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    return model.to(device).eval(), "repo"

def load_mae_via_timm(device):
    import timm
    model = timm.create_model(
        "vit_large_patch16_224", pretrained=True,
        pretrained_cfg_overlay={"hf_hub_id": "timm/vit_large_patch16_224.mae"},
        num_classes=0, global_pool="")
    return model.to(device).eval(), "timm"

def load_mae(mae_dir, ckpt_path, device, use_timm=False):
    if use_timm:
        return load_mae_via_timm(device)
    repo_ok = os.path.exists(os.path.join(mae_dir, "models_mae.py"))
    ckpt_ok = os.path.exists(ckpt_path)
    if repo_ok and ckpt_ok:
        return load_mae_from_repo(mae_dir, ckpt_path, device)
    return load_mae_via_timm(device)

def encode_batch(model, tensor, source):
    with torch.no_grad():
        if source == "repo":
            latent, _, _ = model.forward_encoder(tensor, mask_ratio=0.0)
            feats = latent[:, 0, :]
        else:
            out = model(tensor)
            feats = out[:, 0, :] if out.ndim == 3 else out
        feats = F.normalize(feats.float(), dim=-1)
    return feats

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

def save_h5(path, feats, dmos, names, dataset_name, convention, split, extra=None):
    with h5py.File(path, "w") as f:
        f.create_dataset("feats", data=feats)
        f.create_dataset("dmos", data=dmos)
        f.create_dataset("names", data=np.array([n.encode() for n in names]))
        f.attrs["dataset"] = dataset_name
        f.attrs["feature_dim"] = feats.shape[1]
        f.attrs["dmos_convention"] = convention
        f.attrs["encoder"] = "MAE ViT-L/16 (He et al. CVPR 2022)"
        f.attrs["split"] = split
        if extra:
            for k,v in extra.items(): f.attrs[k] = str(v)
    print(f"  Saved: {os.path.basename(path)} ({feats.shape[0]} x {feats.shape[1]}d)")

def extract_features(image_keys, image_dir, model, source, device,
                     dataset_name, batch_size, livec_lookup=None):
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
                tensors.append(_mae_tf(img)); loaded.append(key)
            except Exception as e:
                failed.append((key, str(e)))
        if not loaded: continue

        tensor = torch.stack(tensors).to(device)
        feats  = encode_batch(model, tensor, source)
        all_feats.append(feats.cpu().numpy())
        valid_keys.extend(loaded)

    if failed:
        print(f"  Warning: {len(failed)} images failed")
    out = np.vstack(all_feats).astype(np.float32)
    assert out.shape[1] == 1024
    return out, valid_keys

def run_dataset(dataset_name, model, source, skip_existing=True):
    print(f"\n{'='*60}\n  DATASET: {dataset_name.upper()}\n{'='*60}")
    image_dir = IMAGE_DIRS[dataset_name]
    out_dir   = os.path.join(FEAT_DIR, dataset_name)
    train_h5  = os.path.join(out_dir, "mae_train.h5")
    test_h5   = os.path.join(out_dir, "mae_test.h5")
    os.makedirs(out_dir, exist_ok=True)

    if skip_existing and os.path.exists(train_h5) and os.path.exists(test_h5):
        print("  Both H5 files exist -- skipping."); return

    train_names, y_train, convention = load_arniqa_split(FEAT_DIR, dataset_name, "train")
    test_names,  y_test,  _          = load_arniqa_split(FEAT_DIR, dataset_name, "test")

    livec_lookup = build_livec_lookup(image_dir) if dataset_name in RECURSIVE_DATASETS else None

    if not (skip_existing and os.path.exists(train_h5)):
        feats_tr, valid_tr = extract_features(train_names, image_dir, model, source,
                                              DEVICE, dataset_name, BATCH_SIZE, livec_lookup)
        name_dmos = dict(zip(train_names, y_train))
        y_tr = np.array([name_dmos[n] for n in valid_tr], dtype=np.float32)
        save_h5(train_h5, feats_tr, y_tr, valid_tr, dataset_name, convention, "train",
               extra={"mae_source": source})

    if not (skip_existing and os.path.exists(test_h5)):
        feats_te, valid_te = extract_features(test_names, image_dir, model, source,
                                              DEVICE, dataset_name, BATCH_SIZE, livec_lookup)
        name_dmos = dict(zip(test_names, y_test))
        y_te = np.array([name_dmos[n] for n in valid_te], dtype=np.float32)
        save_h5(test_h5, feats_te, y_te, valid_te, dataset_name, convention, "test",
               extra={"mae_source": source})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--use_timm", action="store_true")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--mae_ckpt", type=str, default=MAE_CKPT)
    args = parser.parse_args()
    BATCH_SIZE = args.batch_size

    print(f"Device: {DEVICE} | Datasets: {args.datasets}")
    model, source = load_mae(MAE_DIR, args.mae_ckpt, DEVICE, args.use_timm)
    print(f"Loaded via: {source}")
    for ds in args.datasets:
        run_dataset(ds, model, source, skip_existing=not args.force)
    print("\nAll 5 encoders extracted. Ready for Phase 1.")
