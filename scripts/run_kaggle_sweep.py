"""Dual-T4 sharded and auto-resuming Kaggle sweep runner for HeteroComp-FL."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.baselines import list_baselines  # noqa: E402
from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, load_dataset_bundle  # noqa: E402
from heterocomp.fl.runner import _FROM_CFG, run_fl_experiment  # noqa: E402
from heterocomp.runtime.kaggle import (  # noqa: E402
    SweepJob,
    TimeBudgetGuard,
    build_sweep_jobs,
    is_run_complete,
    shard_jobs,
)


def make_fl_executor(
    radio_speed: str = "500kbps",
    lr: float | None = None,
    download_public: bool = False,
    skip_missing_datasets: bool = False,
    sufficient_contraction_delta: float | None = _FROM_CFG,
) -> Callable[[SweepJob, dict[str, Any], Path], None]:
    """Create a job executor that caches loaded DatasetBundles per (dataset, seed)."""
    cache: dict[tuple[str, int], DatasetBundle | None] = {}

    def _executor(job: SweepJob, cfg: dict[str, Any], run_dir: Path) -> None:
        key = (job.dataset, job.seed)
        if key not in cache:
            try:
                cache[key] = load_dataset_bundle(
                    job.dataset,
                    cfg,
                    seed=job.seed,
                    download=download_public and job.dataset != "edge_iiot",
                )
            except FileNotFoundError as exc:
                if skip_missing_datasets:
                    print(f"[Kaggle Sweep] Skipping missing dataset {job.dataset}: {exc}")
                    cache[key] = None
                else:
                    raise
        bundle = cache[key]
        if bundle is None:
            return

        effective_speed = job.radio_speed or radio_speed
        summary = run_fl_experiment(
            cfg=cfg,
            bundle=bundle,
            track=job.track,
            method=job.method,
            seed=job.seed,
            run_dir=run_dir,
            alpha=job.alpha,
            radio_speed=effective_speed,
            lr=lr,
            sufficient_contraction_delta=sufficient_contraction_delta,
        )
        print(
            f"[Done] {effective_speed}/{job.track}/{job.dataset}/{job.method}/seed_{job.seed} -> "
            f"test={summary['final_test_score']:.4f}, bytes={summary['total_sim_bytes']}",
            flush=True,
        )

    return _executor


def run_sweep(
    cfg: dict[str, Any],
    jobs: list[SweepJob],
    guard: TimeBudgetGuard,
    auto_resume: bool = True,
    dry_run: bool = False,
    executor: Callable[[SweepJob, dict[str, Any], Path], None] | None = None,
) -> dict[str, int]:
    """Execute sharded sweep jobs with auto-resume and 11.5h session timeout guard."""
    run_root = Path(cfg["paths"]["run_root"])
    exec_fn = executor or make_fl_executor()
    stats = {"total": len(jobs), "skipped_complete": 0, "executed": 0, "stopped_budget": 0}

    for job in jobs:
        out_dir = job.run_dir(run_root)
        if auto_resume and is_run_complete(out_dir):
            stats["skipped_complete"] += 1
            continue

        if not guard.has_budget():
            stats["stopped_budget"] += 1
            print(
                f"[Kaggle Sweep] Stopping cleanly with "
                f"{guard.remaining_seconds() / 60.0:.1f} min remaining."
            )
            break

        if dry_run:
            print(f"[DRY-RUN] Would run {job} -> {out_dir}")
            stats["executed"] += 1
            continue

        exec_fn(job, cfg, out_dir)
        if (out_dir / "summary.json").is_file():
            stats["executed"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sharded HeteroComp-FL sweep on Kaggle.")
    parser.add_argument("--config", default="configs/kaggle.yaml", help="Config YAML path.")
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["track_a", "track_b"],
        choices=["track_a", "track_b"],
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--alphas", nargs="+", type=float, default=None)
    parser.add_argument("--run-subroot", default=None, help="Optional subdir under run_root (e.g. ablations/no_ef).")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--radio-speed", default="500kbps", choices=["100kbps", "500kbps", "2mbps"])
    parser.add_argument(
        "--radio-speeds",
        nargs="+",
        default=None,
        choices=["100kbps", "500kbps", "2mbps"],
        help="Optional list of radio profiles to sweep cleanly into separate subdirs.",
    )
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sufficient-contraction", type=float, default=None)
    parser.add_argument("--no-sufficient-contraction", action="store_true")
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.num_shards > 1:
        per_shard_threads = max(1, (os.cpu_count() or 2) // args.num_shards)
        torch.set_num_threads(per_shard_threads)
    if args.run_subroot:
        cfg["paths"]["run_root"] = str(Path(cfg["paths"]["run_root"]) / args.run_subroot)
    runtime_cfg = cfg.get("runtime", {})
    datasets = args.datasets or list(cfg["datasets"].keys())
    methods = args.methods or ["heterocomp", *list_baselines()]
    seeds = args.seeds or list(cfg["seeds"])
    alphas = list(args.alphas) if args.alphas is not None else list(cfg["partitions"]["track_b"]["alphas"])
    radio_speeds = args.radio_speeds or [args.radio_speed]
    max_hours = args.max_hours or float(runtime_cfg.get("session_budget_hours", 11.5))

    all_jobs = build_sweep_jobs(
        tracks=args.tracks,
        datasets=datasets,
        methods=methods,
        seeds=seeds,
        track_b_alphas=alphas,
        radio_speeds=radio_speeds,
    )
    sharded = shard_jobs(all_jobs, shard_index=args.shard_index, num_shards=args.num_shards)
    print(
        f"[Kaggle Sweep] Shard {args.shard_index}/{args.num_shards}: "
        f"{len(sharded)} of {len(all_jobs)} total jobs | max_hours={max_hours}"
    )

    guard = TimeBudgetGuard(max_hours=max_hours)
    suff_delta: Any = (
        None
        if args.no_sufficient_contraction
        else (args.sufficient_contraction if args.sufficient_contraction is not None else _FROM_CFG)
    )
    executor = make_fl_executor(
        radio_speed=args.radio_speed,
        lr=args.lr,
        download_public=args.download_public,
        skip_missing_datasets=args.skip_missing_datasets,
        sufficient_contraction_delta=suff_delta,
    )
    stats = run_sweep(
        cfg=cfg,
        jobs=sharded,
        guard=guard,
        auto_resume=not args.no_resume,
        dry_run=args.dry_run,
        executor=executor,
    )
    print(f"[Kaggle Sweep] Summary: {stats}")


if __name__ == "__main__":
    main()
