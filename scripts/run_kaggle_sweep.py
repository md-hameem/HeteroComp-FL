"""Dual-T4 sharded and auto-resuming Kaggle sweep runner for HeteroComp-FL."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from heterocomp.baselines import list_baselines
from heterocomp.config import load_config
from heterocomp.runtime.kaggle import (
    SweepJob,
    TimeBudgetGuard,
    build_sweep_jobs,
    is_run_complete,
    shard_jobs,
)


def _default_executor(job: SweepJob, cfg: dict[str, Any], run_dir: Path) -> None:
    raise NotImplementedError(
        f"Training loop for {job.method} ({job.dataset}, {job.track}) is not yet wired. "
        f"Resolved output directory: {run_dir}. Complete Step 0 and FL runner integration first."
    )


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
    exec_fn = executor or _default_executor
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

        out_dir.mkdir(parents=True, exist_ok=True)
        exec_fn(job, cfg, out_dir)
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
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    runtime_cfg = cfg.get("runtime", {})
    datasets = args.datasets or list(cfg["datasets"].keys())
    methods = args.methods or ["heterocomp", *list_baselines()]
    seeds = args.seeds or list(cfg["seeds"])
    alphas = list(cfg["partitions"]["track_b"]["alphas"])
    max_hours = args.max_hours or float(runtime_cfg.get("session_budget_hours", 11.5))

    all_jobs = build_sweep_jobs(
        tracks=args.tracks,
        datasets=datasets,
        methods=methods,
        seeds=seeds,
        track_b_alphas=alphas,
    )
    sharded = shard_jobs(all_jobs, shard_index=args.shard_index, num_shards=args.num_shards)
    print(
        f"[Kaggle Sweep] Shard {args.shard_index}/{args.num_shards}: "
        f"{len(sharded)} of {len(all_jobs)} total jobs | max_hours={max_hours}"
    )

    guard = TimeBudgetGuard(max_hours=max_hours)
    stats = run_sweep(
        cfg=cfg,
        jobs=sharded,
        guard=guard,
        auto_resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    print(f"[Kaggle Sweep] Summary: {stats}")


if __name__ == "__main__":
    main()
