"""
mount.py
--------
Google Drive mount and centralised path configuration.
Import this at the top of every other script:

    from mount import cfg

All other scripts read paths from the cfg dict — change DRIVE_ROOT
here and everything else follows.
"""

import os

# ── Change this if your Drive layout differs ──────────────────────────────────
DRIVE_ROOT = '/content/drive/MyDrive/RAG_krr_iiit'
# ─────────────────────────────────────────────────────────────────────────────


def mount_drive():
    """Mount Google Drive. Safe to call multiple times (no-op if mounted)."""
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("[mount] Drive mounted.")
    except ImportError:
        print("[mount] Not in Colab — skipping Drive mount.")


def get_cfg(drive_root: str = DRIVE_ROOT) -> dict:
    """Return a dict of all project paths, creating directories as needed."""
    cfg = {
        'drive_root':    drive_root,
        'data_dir':      os.path.join(drive_root, 'data', 'kadid10k'),
        'image_dir':     os.path.join(drive_root, 'data', 'kadid10k', 'images'),
        'dmos_file':     os.path.join(drive_root, 'data', 'kadid10k', 'dmos.csv'),
        'feat_dir':      os.path.join(drive_root, 'features'),
        'results_dir':   os.path.join(drive_root, 'results'),
        'arniqa_dir':    '/content/ARNIQA',
        'contrique_dir': '/content/CONTRIQUE',
        'contrique_ckpt': '/content/CONTRIQUE/models/CONTRIQUE_checkpoint25.tar',
    }
    for key in ('feat_dir', 'results_dir'):
        os.makedirs(cfg[key], exist_ok=True)
    return cfg


def verify_cfg(cfg: dict):
    """Check that required files and directories exist."""
    checks = {
        'image_dir': cfg['image_dir'],
        'dmos_file': cfg['dmos_file'],
    }
    all_ok = True
    for name, path in checks.items():
        exists = os.path.exists(path)
        status = '✓' if exists else '✗'
        print(f"  [{status}] {name}: {path}")
        if not exists:
            all_ok = False

    if all_ok:
        n_images = len([f for f in os.listdir(cfg['image_dir'])
                        if f.endswith('.png')])
        print(f"  [✓] images found: {n_images}")
    return all_ok


if __name__ == '__main__':
    mount_drive()
    cfg = get_cfg()
    print("\n[config] Project paths:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print("\n[config] Verifying required files:")
    verify_cfg(cfg)
