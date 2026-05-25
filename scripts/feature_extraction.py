"""
feature_extraction.py
---------------------
Extract ARNIQA (256-dim) and CONTRIQUE (512-dim after PCA) features
for all KADID-10k images and save to .h5 files on Drive.

Skips extraction if .h5 files already exist — safe to re-run.

Usage:
    python scripts/feature_extraction.py
"""

import os
import sys
import csv
import pickle
import argparse

import h5py
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from mount import mount_drive, get_cfg

import warnings
warnings.filterwarnings('ignore')

TRAIN_RATIO = 0.80
PCA_DIM     = 512
BATCH_SIZE  = 64
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── DMOS loading ──────────────────────────────────────────────────────────────

def load_and_split_dmos(dmos_file: str, train_ratio: float = 0.80):
    """
    Load DMOS scores and split by reference image to avoid content leakage.
    Returns (train_dict, test_dict) mapping image filename → DMOS score.
    """
    scores = {}
    with open(dmos_file, newline='') as f:
        reader = csv.reader(f)
        raw_header = next(reader)
        header = {name.strip(): i for i, name in enumerate(raw_header)}
        assert 'dist_img' in header and 'dmos' in header, \
            f"Unexpected CSV header: {raw_header}"
        dc, mc = header['dist_img'], header['dmos']
        for row in reader:
            if len(row) <= max(dc, mc):
                continue
            try:
                scores[row[dc].strip()] = float(row[mc].strip())
            except ValueError:
                continue

    ref_ids   = sorted(set(k.split('_')[0] for k in scores))
    split_idx = int(len(ref_ids) * train_ratio)
    train_refs = set(ref_ids[:split_idx])
    test_refs  = set(ref_ids[split_idx:])

    tr = {k: v for k, v in scores.items() if k.split('_')[0] in train_refs}
    te = {k: v for k, v in scores.items() if k.split('_')[0] in test_refs}
    assert len(set(tr) & set(te)) == 0, "Data leakage detected in split!"
    print(f"[dmos] train={len(tr)}  test={len(te)}  leakage=NONE")
    return tr, te


# ── ARNIQA ────────────────────────────────────────────────────────────────────

def _centre_crops(img: Image.Image, size: int = 224):
    w, h = img.size
    cx, cy = w // 2, h // 2
    s = size

    def crop(l, t):
        l = max(0, min(l, w - s))
        t = max(0, min(t, h - s))
        return img.crop((l, t, l + s, t + s))

    return [
        crop(cx - s // 2, cy - s // 2),
        crop(0, 0), crop(w - s, 0),
        crop(0, h - s), crop(w - s, h - s),
    ]


def extract_arniqa(image_names, image_dir, encoder, device):
    """
    For each image, extract embeddings at full and half scale,
    mean-pool 5 crops each, concatenate → 256-dim vector.
    """
    norm_tf   = transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
    to_tensor = transforms.ToTensor()

    def img_to_tensor(img):
        crops = _centre_crops(img)
        return norm_tf(torch.stack([to_tensor(c) for c in crops]))

    feats, valid = [], []
    for name in tqdm(image_names, desc='  ARNIQA'):
        path = os.path.join(image_dir, name)
        if not os.path.exists(path):
            continue
        try:
            img = Image.open(path).convert('RGB')
            if img.size[0] < 224 or img.size[1] < 224:
                img = transforms.Resize(256)(img)
            img_ds = transforms.Resize(
                (img.size[1] // 2, img.size[0] // 2))(img)
            if img_ds.size[0] < 224 or img_ds.size[1] < 224:
                img_ds = transforms.Resize(256)(img_ds)

            tf = img_to_tensor(img).to(device)
            th = img_to_tensor(img_ds).to(device)

            with torch.no_grad():
                _, ef = encoder(tf)
                _, eh = encoder(th)
                f = torch.cat([ef.mean(0), eh.mean(0)])  # 256-dim

            feats.append(f.cpu().numpy())
            valid.append(name)
        except Exception:
            pass

    return np.vstack(feats).astype(np.float32), valid


# ── CONTRIQUE ─────────────────────────────────────────────────────────────────

def extract_contrique_raw(image_names, image_dir, model, device,
                          batch_size: int = 64):
    """
    Extract raw 4096-dim CONTRIQUE features (out[4] + out[5]),
    L2-normalised. PCA reduction happens separately.
    """
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    feats, valid = [], []

    for start in tqdm(range(0, len(image_names), batch_size),
                      desc='  CONTRIQUE'):
        batch = image_names[start:start + batch_size]
        imgs, loaded = [], []
        for name in batch:
            path = os.path.join(image_dir, name)
            if not os.path.exists(path):
                continue
            try:
                imgs.append(tf(Image.open(path).convert('RGB')))
                loaded.append(name)
            except Exception:
                pass
        if not loaded:
            continue

        t  = torch.stack(imgs).to(device)
        th = torch.nn.functional.interpolate(
            t, scale_factor=0.5, mode='bilinear', align_corners=False)

        with torch.no_grad():
            outs = model(t, th)
            assert len(outs) == 8, f"Expected 8 outputs, got {len(outs)}"
            f = torch.cat([outs[4], outs[5]], dim=1).float()
            f = f / (f.norm(dim=-1, keepdim=True) + 1e-8)

        feats.append(f.cpu().numpy())
        valid.extend(loaded)

    return np.vstack(feats).astype(np.float32), valid


# ── Main ──────────────────────────────────────────────────────────────────────

def run(cfg):
    dmos_file = cfg['dmos_file']
    image_dir = cfg['image_dir']
    feat_dir  = cfg['feat_dir']

    arniqa_train_h5    = os.path.join(feat_dir, 'arniqa_train.h5')
    arniqa_test_h5     = os.path.join(feat_dir, 'arniqa_test.h5')
    contrique_train_h5 = os.path.join(feat_dir, 'contrique_train.h5')
    contrique_test_h5  = os.path.join(feat_dir, 'contrique_test.h5')
    pca_path           = os.path.join(feat_dir, 'contrique_pca.pkl')
    meta_path          = os.path.join(feat_dir, 'contrique_meta.txt')

    print(f"[extract] Device: {DEVICE}")

    # ── DMOS split ────────────────────────────────────────────────────────────
    print("\n[extract] Loading DMOS...")
    train_dict, test_dict = load_and_split_dmos(dmos_file, TRAIN_RATIO)
    train_names = sorted(train_dict.keys())
    test_names  = sorted(test_dict.keys())

    # ── ARNIQA ────────────────────────────────────────────────────────────────
    if not (os.path.exists(arniqa_train_h5) and
            os.path.exists(arniqa_test_h5)):
        print("\n[extract] Loading ARNIQA encoder...")
        sys.path.insert(0, cfg['arniqa_dir'])
        from models.resnet import ResNet
        enc = ResNet(embedding_dim=128, pretrained=True, use_norm=True)
        state = torch.hub.load_state_dict_from_url(
            'https://github.com/miccunifi/ARNIQA/releases/download/'
            'weights/ARNIQA.pth',
            progress=True, map_location='cpu')
        enc.load_state_dict(state)
        enc = enc.to(DEVICE).eval()

        for split, names, score_dict, h5_path in [
            ('train', train_names, train_dict, arniqa_train_h5),
            ('test',  test_names,  test_dict,  arniqa_test_h5),
        ]:
            print(f"\n[extract] ARNIQA {split}...")
            f, valid = extract_arniqa(names, image_dir, enc, DEVICE)
            y = np.array([score_dict[n] for n in valid], dtype=np.float32)
            with h5py.File(h5_path, 'w') as hf:
                hf.create_dataset('feats', data=f)
                hf.create_dataset('dmos',  data=y)
                hf.create_dataset('names',
                                  data=np.array([n.encode() for n in valid]))
            print(f"  Saved: {f.shape} → {h5_path}")

        del enc
        torch.cuda.empty_cache()
    else:
        print("[extract] ARNIQA .h5 files exist, skipping.")

    # ── CONTRIQUE ─────────────────────────────────────────────────────────────
    if not (os.path.exists(contrique_train_h5) and
            os.path.exists(contrique_test_h5)):
        print("\n[extract] Loading CONTRIQUE model...")
        sys.path.insert(0, cfg['contrique_dir'])
        sys.path.insert(0, os.path.join(cfg['contrique_dir'], 'modules'))
        from modules.CONTRIQUE_model import CONTRIQUE_model
        from modules.network import get_network

        enc2   = get_network('resnet50', pretrained=False)
        args2  = argparse.Namespace(device=DEVICE)
        model2 = CONTRIQUE_model(args2, enc2, 2048)
        state2 = torch.load(cfg['contrique_ckpt'],
                            map_location=str(DEVICE))
        model2.load_state_dict(
            {k.replace('module.', ''): v for k, v in state2.items()},
            strict=True)
        model2 = model2.to(DEVICE).eval()

        # Load names from ARNIQA h5 to guarantee same ordering
        with h5py.File(arniqa_train_h5, 'r') as hf:
            tr_names_h5 = [n.decode() for n in hf['names'][:]]
            y_tr_h5     = hf['dmos'][:]
        with h5py.File(arniqa_test_h5, 'r') as hf:
            te_names_h5 = [n.decode() for n in hf['names'][:]]
            y_te_h5     = hf['dmos'][:]

        print("\n[extract] CONTRIQUE train (raw)...")
        raw_tr, v_tr = extract_contrique_raw(
            tr_names_h5, image_dir, model2, DEVICE, BATCH_SIZE)
        assert v_tr == tr_names_h5, "Name mismatch on train split"

        print("[extract] Fitting PCA on train only...")
        pca  = PCA(n_components=PCA_DIM, random_state=42)
        f_tr = normalize(pca.fit_transform(raw_tr),
                         axis=1, norm='l2').astype(np.float32)
        ev   = pca.explained_variance_ratio_.sum()
        print(f"  PCA explained variance: {ev * 100:.1f}%")

        with open(pca_path, 'wb') as pf:
            pickle.dump(pca, pf)
        with open(meta_path, 'w') as mf:
            mf.write(f"PCA dim: {PCA_DIM}\n"
                     f"Explained variance: {ev * 100:.2f}%\n"
                     f"whiten: False\n"
                     f"post-PCA norm: L2\n"
                     f"fit on: train only\n")

        with h5py.File(contrique_train_h5, 'w') as hf:
            hf.create_dataset('feats', data=f_tr)
            hf.create_dataset('dmos',  data=y_tr_h5)
            hf.create_dataset('names',
                              data=np.array([n.encode() for n in v_tr]))
        print(f"  Saved: {f_tr.shape} → {contrique_train_h5}")

        print("\n[extract] CONTRIQUE test (raw)...")
        raw_te, v_te = extract_contrique_raw(
            te_names_h5, image_dir, model2, DEVICE, BATCH_SIZE)
        assert v_te == te_names_h5, "Name mismatch on test split"

        with open(pca_path, 'rb') as pf:
            pca = pickle.load(pf)
        f_te = normalize(pca.transform(raw_te),
                         axis=1, norm='l2').astype(np.float32)

        with h5py.File(contrique_test_h5, 'w') as hf:
            hf.create_dataset('feats', data=f_te)
            hf.create_dataset('dmos',  data=y_te_h5)
            hf.create_dataset('names',
                              data=np.array([n.encode() for n in v_te]))
        print(f"  Saved: {f_te.shape} → {contrique_test_h5}")

        del model2
        torch.cuda.empty_cache()
    else:
        print("[extract] CONTRIQUE .h5 files exist, skipping.")

    # ── Final alignment check ─────────────────────────────────────────────────
    with h5py.File(arniqa_train_h5,    'r') as hf: atr = [n.decode() for n in hf['names'][:]]
    with h5py.File(arniqa_test_h5,     'r') as hf: ate = [n.decode() for n in hf['names'][:]]
    with h5py.File(contrique_train_h5, 'r') as hf: ctr = [n.decode() for n in hf['names'][:]]
    with h5py.File(contrique_test_h5,  'r') as hf: cte = [n.decode() for n in hf['names'][:]]

    assert atr == ctr and ate == cte, "Name alignment failed between ARNIQA and CONTRIQUE!"
    assert len(set(atr) & set(ate)) == 0, "Leakage between train and test!"
    print("\n[extract] ✓ Name alignment passed | ✓ No leakage")
    print("[extract] Feature extraction complete.")


if __name__ == '__main__':
    mount_drive()
    cfg = get_cfg()
    run(cfg)
