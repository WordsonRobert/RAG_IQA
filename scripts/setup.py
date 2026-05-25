"""
setup.py
--------
Clone ARNIQA and CONTRIQUE repositories and download the CONTRIQUE
pretrained checkpoint. Run this once per Colab session (repos do not
persist after runtime reset).

Usage:
    python scripts/setup.py
"""

import os
import subprocess
from mount import mount_drive, get_cfg


def clone_repo(url: str, dest: str, name: str):
    if os.path.exists(dest):
        print(f"[setup] {name} already exists at {dest}")
    else:
        print(f"[setup] Cloning {name}...")
        subprocess.run(['git', 'clone', url, dest], check=True)
        print(f"[setup] {name} cloned.")


def download_contrique_checkpoint(ckpt_path: str):
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    if os.path.exists(ckpt_path):
        size_mb = os.path.getsize(ckpt_path) / 1e6
        print(f"[setup] CONTRIQUE checkpoint exists ({size_mb:.0f} MB)")
    else:
        print("[setup] Downloading CONTRIQUE checkpoint (~107 MB)...")
        url = ('https://utexas.box.com/shared/static/'
               'rhpa8nkcfzpvdguo97n2d5dbn4qb03z8.tar')
        subprocess.run(
            ['wget', '-q', '--show-progress', url, '-O', ckpt_path],
            check=True
        )
        print("[setup] Checkpoint downloaded.")


def install_dependencies():
    print("[setup] Installing Python dependencies...")
    subprocess.run(['pip', 'install', 'timm', '-q'], check=True)
    print("[setup] Done.")


if __name__ == '__main__':
    mount_drive()
    cfg = get_cfg()

    install_dependencies()

    clone_repo(
        url='https://github.com/miccunifi/ARNIQA.git',
        dest=cfg['arniqa_dir'],
        name='ARNIQA'
    )
    clone_repo(
        url='https://github.com/pavancm/CONTRIQUE.git',
        dest=cfg['contrique_dir'],
        name='CONTRIQUE'
    )
    download_contrique_checkpoint(cfg['contrique_ckpt'])

    print("\n[setup] All done. Proceed to feature_extraction.py")
