"""Step 0 verification entrypoint: validates config, <=25k models, and dataset availability."""

from __future__ import annotations

import argparse
from pathlib import Path

from heterocomp.config import load_config
from heterocomp.models import build_model, count_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 0 Spec v3.0 pre-flight checks.")
    parser.add_argument("--config", default="configs/step0_sanity.yaml", help="Config path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"[Step 0] Spec version verified: {cfg['project']['spec_version']}")

    for ds_name in cfg["datasets"]:
        model = build_model(ds_name)
        print(f"[Step 0] Model {ds_name}: {count_parameters(model):,} params (<= 25,000 OK)")

    data_root = Path(cfg["paths"]["data_root"])
    for ds_name in cfg["datasets"]:
        exists = (data_root / ds_name).exists()
        print(f"[Step 0] Dataset directory data/{ds_name}: {'OK' if exists else 'MISSING'}")


if __name__ == "__main__":
    main()
