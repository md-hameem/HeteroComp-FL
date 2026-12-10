"""Step 0 dataset schema and ordering inspection CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from heterocomp.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect local datasets before Step 0 training.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = Path(cfg["paths"]["data_root"])
    print(f"Checking data_root: {data_root.resolve()}")
    for name, ds_cfg in cfg["datasets"].items():
        ds_dir = data_root / name
        status = "FOUND" if ds_dir.exists() else "MISSING (download required)"
        print(f"  - {name} ({ds_cfg['version']}): {status}")


if __name__ == "__main__":
    main()
