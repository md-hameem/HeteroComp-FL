"""Kaggle environment bootstrapper.

Inspects T4 GPU, CPU, RAM, and /kaggle/working disk space, installs `flwr==1.45.0`
and `heterocomp-fl` without reinstalling Kaggle's pre-installed PyTorch stack,
verifies dataset mount paths, and optionally downloads public CC BY 4.0 datasets.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _ensure_dependencies(install_deps: bool) -> None:
    if not install_deps:
        return
    cmds: list[list[str]] = []
    if importlib.util.find_spec("flwr") is None:
        cmds.append([sys.executable, "-m", "pip", "install", "-q", "flwr==1.45.0"])
    cmds.append(
        [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", "."]
    )
    for cmd in cmds:
        print(f"[Kaggle Setup] Running: {' '.join(cmd)}")
        subprocess.check_call(cmd, cwd=ROOT_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap Kaggle T4 environment for HeteroComp-FL.")
    parser.add_argument("--config", default="configs/kaggle.yaml", help="Path to Kaggle config.")
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Install flwr==1.45.0 (if missing) and editable heterocomp-fl package.",
    )
    parser.add_argument(
        "--download-public",
        action="store_true",
        help="Download public UCI-HAR and WISDM v2.0 datasets into data_root if missing.",
    )
    args = parser.parse_args()

    _ensure_dependencies(args.install_deps)

    import psutil
    import torch

    from heterocomp.config import load_config
    from heterocomp.data.loaders import ensure_uci_har, ensure_wisdm, resolve_dataset_dir
    from heterocomp.runtime.kaggle import is_kaggle_environment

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

    cfg = load_config(args.config)
    data_root = Path(cfg["paths"]["data_root"])
    print(f"[Kaggle Setup] Checking data_root: {data_root}")

    if args.download_public:
        for ds_name, fn in (("uci_har", ensure_uci_har), ("wisdm", ensure_wisdm)):
            target_dir = resolve_dataset_dir(data_root, ds_name)
            if target_dir.exists():
                continue
            write_dir = (
                Path("/kaggle/working/data") / ds_name
                if str(data_root).startswith("/kaggle/input")
                else data_root / ds_name
            )
            try:
                fn(write_dir)
                print(f"[Kaggle Setup] Public dataset {ds_name} ready at {write_dir}")
            except OSError as exc:
                print(f"[Kaggle Setup] Warning: could not download {ds_name}: {exc}")

    for ds_name in cfg["datasets"]:
        ds_dir = resolve_dataset_dir(data_root, ds_name)
        print(f"  - {ds_name}: {'FOUND' if ds_dir.exists() else 'MISSING'} ({ds_dir})")


if __name__ == "__main__":
    main()
