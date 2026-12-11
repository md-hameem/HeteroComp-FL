"""Kaggle T4 x2 sweep orchestration, dual-GPU sharding, and auto-resume helpers."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SweepJob:
    """Single reproducible FL experiment unit."""

    track: str
    dataset: str
    method: str
    seed: int
    alpha: float | None = None
    radio_speed: str | None = None

    def run_dir(self, run_root: str | Path) -> Path:
        """Return canonical Spec v3.0 run directory path."""
        track_dir = f"{self.track}_alpha{self.alpha}" if self.alpha is not None else self.track
        base = Path(run_root) / self.radio_speed if self.radio_speed is not None else Path(run_root)
        return base / track_dir / self.dataset / self.method / f"seed_{self.seed}"


class TimeBudgetGuard:
    """Stops launching new jobs safely before Kaggle's 12-hour hard timeout."""

    def __init__(self, max_hours: float = 11.5) -> None:
        self.start_monotonic = time.monotonic()
        self.max_seconds = float(max_hours) * 3600.0

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_monotonic

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed_seconds())

    def has_budget(self, min_margin_seconds: float = 300.0) -> bool:
        """Return True if at least `min_margin_seconds` remain in session budget."""
        return self.remaining_seconds() > min_margin_seconds


def is_kaggle_environment() -> bool:
    """Detect whether execution is inside a Kaggle notebook container."""
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def is_run_complete(run_dir: Path) -> bool:
    """Return True if `summary.json` exists and parses cleanly for auto-resume."""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "reached_target" in data
    except (OSError, json.JSONDecodeError):
        return False


def build_sweep_jobs(
    tracks: Sequence[str],
    datasets: Sequence[str],
    methods: Sequence[str],
    seeds: Sequence[int],
    track_b_alphas: Sequence[float] = (0.1, 0.5),
    radio_speeds: Sequence[str | None] | None = None,
) -> list[SweepJob]:
    """Generate deterministic ordered list of sweep jobs."""
    speeds: list[str | None] = list(radio_speeds) if radio_speeds is not None else [None]
    jobs: list[SweepJob] = []
    for speed in speeds:
        for track in tracks:
            alphas: list[float | None] = list(track_b_alphas) if track == "track_b" else [None]
            for alpha in alphas:
                for dataset in datasets:
                    for method in methods:
                        for seed in seeds:
                            jobs.append(
                                SweepJob(
                                    track=track,
                                    dataset=dataset,
                                    method=method,
                                    seed=int(seed),
                                    alpha=alpha,
                                    radio_speed=speed,
                                )
                            )
    return jobs


def shard_jobs(jobs: Sequence[SweepJob], shard_index: int, num_shards: int) -> list[SweepJob]:
    """Deterministically partition jobs across dual T4 GPUs (num_shards=2) or multi-session."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index {shard_index} out of range [0, {num_shards})")
    return [job for idx, job in enumerate(jobs) if idx % num_shards == shard_index]
