"""Kaggle environment bootstrapper.

Inspects T4 GPU, CPU, RAM, and /kaggle/working disk space, installs `flwr==1.45.0`
and `heterocomp-fl` without reinstalling Kaggle's pre-installed PyTorch stack,
and verifies dataset mount paths.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
import torch

from heterocomp.config import load_config
from heterocomp.runtime.kaggle import is_kaggle_environment


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap Kaggle T4 environment for HeteroComp-FL.")
    parser.add_argument("--config", default="configs/kaggle.yaml", help="Path to Kaggle config.")
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Install flwr==1.45.0 and editable heterocomp-fl package.",
    )
    args = parser.parse_args()

    print(f"[Kaggle Setup] Detected Kaggle container: {is_kaggle_environment()}")
    print(f"[Kaggle Setup] Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
    print(
        f"[Kaggle Setup] CPU cores: {os.cpu_count()} | "
        f"RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB"
    )

    if torch.cuda.is_available():
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f"[Kaggle Setup] GPUs ({len(gpus)}): {', '.join(gpus)}")
    else:
        print("[Kaggle Setup] CUDA not available (CPU session)")

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    disk = shutil.disk_usage(work_dir)
    print(f"[Kaggle Setup] Free disk at {work_dir}: {disk.free / (1024**3):.1f} GB")

    if args.install_deps:
        cmds = [
            [sys.executable, "-m", "pip", "install", "-q", "flwr==1.45.0"],
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", "."],
        ]
        for cmd in cmds:
            print(f"[Kaggle Setup] Running: {' '.join(cmd)}")
            subprocess.check_call(cmd)

    cfg = load_config(args.config)
    data_root = Path(cfg["paths"]["data_root"])
    print(f"[Kaggle Setup] Checking data_root: {data_root}")
    for ds_name in cfg["datasets"]:
        ds_dir = data_root / ds_name
        print(f"  - {ds_name}: {'FOUND' if ds_dir.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
