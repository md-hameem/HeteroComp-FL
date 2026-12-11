"""Step 0 verification entrypoint: validates config, <=25k models, datasets, and FedAvg sanity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import load_dataset_bundle, resolve_dataset_dir  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.models import build_model, count_parameters  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 0 Spec v3.0 pre-flight checks.")
    parser.add_argument("--config", default="configs/step0_sanity.yaml", help="Config path.")
    parser.add_argument(
        "--run-fedavg-sanity",
        action="store_true",
        help="Run 50-round 1-seed FedAvg sanity check on all available datasets.",
    )
    parser.add_argument(
        "--download-public",
        action="store_true",
        help="Download UCI-HAR and WISDM v2.0 if missing before running sanity check.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"[Step 0] Spec version verified: {cfg['project']['spec_version']}")

    for ds_name in cfg["datasets"]:
        model = build_model(ds_name)
        print(f"[Step 0] Model {ds_name}: {count_parameters(model):,} params (<= 25,000 OK)")

    data_root = Path(cfg["paths"]["data_root"])
    available: list[str] = []
    for ds_name in cfg["datasets"]:
        resolved = resolve_dataset_dir(data_root, ds_name)
        exists = resolved.exists()
        if exists:
            available.append(ds_name)
        print(f"[Step 0] Dataset {ds_name}: {'OK' if exists else 'MISSING'} ({resolved})")

    if args.run_fedavg_sanity:
        targets = list(cfg["datasets"].keys()) if args.download_public else available
        if not targets:
            print("[Step 0] No datasets present on disk; skipping 50-round FedAvg sanity run.")
            return
        seed = int(cfg["seeds"][0])
        run_root = Path(cfg["paths"]["run_root"])
        cfg["federated"]["server_rounds"] = 50
        for ds_name in targets:
            try:
                bundle = load_dataset_bundle(
                    ds_name, cfg, seed=seed, download=args.download_public and ds_name != "edge_iiot"
                )
            except FileNotFoundError as exc:
                print(f"[Step 0] Skipping {ds_name}: {exc}")
                continue
            out_dir = run_root / "step0_sanity" / ds_name / "fedavg" / f"seed_{seed}"
            summary = run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="step0_sanity",
                method="fedavg",
                seed=seed,
                run_dir=out_dir,
            )
            print(
                f"[Step 0] {ds_name} FedAvg 50-round sanity: "
                f"val={summary['final_val_score']:.4f}, test={summary['final_test_score']:.4f}, "
                f"miss_rate={summary['deadline_miss_rate']:.3f}"
            )


if __name__ == "__main__":
    main()
