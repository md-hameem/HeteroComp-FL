"""Validation-only selector for ``stc_best_val`` (Protocol v7 pre-Test freeze)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, load_dataset_bundle  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.repro import protocol_sha256  # noqa: E402
from heterocomp.runtime.kaggle import TimeBudgetGuard, is_run_complete, shard_jobs  # noqa: E402

STC_BEST_VAL_SCHEMA = "stc_best_val_frozen_v1"
DEFAULT_RATIOS: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05)
DEFAULT_BITS: tuple[int, ...] = (1, 2, 4)


@dataclass(frozen=True)
class StcGridJob:
    """One Validation-only static ``(ratio, bit_width)`` arm in the ``stc_best_val`` grid."""

    dataset: str
    track: str
    alpha: float | None
    ratio: float
    bit_width: int
    seed: int = 13
    radio_speed: str = "100kbps_tight"
    csi_sigma: float = 0.20
    csi_backoff: float = 0.90

    @property
    def arm_tag(self) -> str:
        pct = int(round(self.ratio * 100))
        return f"r{pct:02d}_b{self.bit_width}"

    def run_dir(self, run_root: str | Path) -> Path:
        track_tag = f"{self.track}_alpha{self.alpha}" if self.alpha is not None else self.track
        return (
            Path(run_root)
            / "stc_best_val_select"
            / track_tag
            / self.dataset
            / self.arm_tag
            / f"seed_{self.seed}"
        )


def _selector_cfg(
    base_cfg: dict[str, Any],
    *,
    ratio: float,
    bit_width: int,
    dataset: str,
    track: str,
    csi_sigma: float,
    csi_backoff: float,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("data", {})["outer_split_seed"] = 13
    cfg.setdefault("deadlines", {})["enforce_energy_cap"] = True
    cfg.setdefault("federated", {})["server_rounds"] = int(
        base_cfg.get("p2_evidence", {}).get("round_horizon", 200)
    )
    cfg["csi"] = {
        "error_model": "gaussian_log_normal",
        "sigma": float(csi_sigma),
        "backoff_factor": float(csi_backoff),
        "uniform_error_frac": 0.0,
    }
    comp = cfg.setdefault("compression", {})
    comp.setdefault("stc_best_val", {}).setdefault(dataset, {})[track] = {
        "ratio": float(ratio),
        "bit_width": int(bit_width),
    }
    return cfg


def build_stc_selector_jobs(
    cfg: dict[str, Any],
    *,
    ratios: tuple[float, ...] = DEFAULT_RATIOS,
    bits: tuple[int, ...] = DEFAULT_BITS,
    seed: int = 13,
) -> list[StcGridJob]:
    """Build Validation-only static grid jobs ``ratios x bits`` across ``datasets x tracks``."""
    p2 = cfg.get("p2_evidence", {}) or {}
    datasets = [str(d) for d in p2.get("datasets", ("uci_har", "wisdm", "edge_iiot"))]
    tracks_cfg = p2.get(
        "main_tracks",
        [{"track": "track_a", "alpha": None}, {"track": "track_b", "alpha": 0.1}],
    )
    radio_speed = str(p2.get("main_radio_speed", "100kbps_tight"))
    sigma = float(p2.get("csi_sigma", 0.20))
    backoff = float(p2.get("csi_backoff", 0.90))

    jobs: list[StcGridJob] = []
    for t_item in tracks_cfg:
        track = str(t_item["track"])
        alpha = None if t_item.get("alpha") is None else float(t_item["alpha"])
        for ds in datasets:
            for ratio in ratios:
                for b_val in bits:
                    jobs.append(
                        StcGridJob(
                            dataset=ds,
                            track=track,
                            alpha=alpha,
                            ratio=float(ratio),
                            bit_width=int(b_val),
                            seed=seed,
                            radio_speed=radio_speed,
                            csi_sigma=sigma,
                            csi_backoff=backoff,
                        )
                    )
    return jobs


def run_stc_selector(
    cfg: dict[str, Any],
    *,
    num_shards: int = 1,
    shard_index: int = 0,
    download_public: bool = False,
    skip_missing_datasets: bool = False,
) -> dict[str, Any]:
    """Execute Validation-only static grid (never touches Test split)."""
    jobs = build_stc_selector_jobs(cfg)
    sharded = shard_jobs(jobs, num_shards=num_shards, shard_index=shard_index)
    run_root = Path(cfg["paths"]["run_root"])
    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    bundle_cache: dict[str, DatasetBundle | None] = {}
    executed = 0
    skipped_complete = 0

    for job in sharded:
        run_dir = job.run_dir(run_root)
        if is_run_complete(run_dir):
            skipped_complete += 1
            continue
        if not guard.has_budget():
            break
        if job.dataset not in bundle_cache:
            try:
                bundle_cache[job.dataset] = load_dataset_bundle(
                    job.dataset,
                    cfg,
                    seed=job.seed,
                    download=download_public and job.dataset != "edge_iiot",
                    outer_split_seed=13,
                )
            except FileNotFoundError:
                if skip_missing_datasets:
                    bundle_cache[job.dataset] = None
                else:
                    raise
        bundle = bundle_cache[job.dataset]
        if bundle is None:
            continue
        job_cfg = _selector_cfg(
            cfg,
            ratio=job.ratio,
            bit_width=job.bit_width,
            dataset=job.dataset,
            track=job.track,
            csi_sigma=job.csi_sigma,
            csi_backoff=job.csi_backoff,
        )
        summary = run_fl_experiment(
            cfg=job_cfg,
            bundle=bundle,
            track=job.track,
            method="stc_best_val",
            seed=job.seed,
            run_dir=run_dir,
            alpha=job.alpha,
            radio_speed=job.radio_speed,
            lambda_rd=0.0,
            csi_error_model="gaussian_log_normal",
            csi_error_sigma=job.csi_sigma,
            csi_backoff_factor=job.csi_backoff,
            skip_test_eval=True,
        )
        executed += 1
        print(
            f"[stc_best_val] {job.dataset}/{job.track}/{job.arm_tag} -> "
            f"val_ema={summary['final_val_score']:.4f}, bytes={summary['total_sim_bytes']}",
            flush=True,
        )
    return {"total_shard": len(sharded), "executed": executed, "skipped_complete": skipped_complete}


def freeze_stc_best_val(
    cfg: dict[str, Any],
    *,
    output_path: str | Path | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Select max final Val EMA (tie-break min bytes) per ``(dataset, track)`` and freeze JSON."""
    jobs = build_stc_selector_jobs(cfg)
    run_root = Path(cfg["paths"]["run_root"])
    p2 = cfg.get("p2_evidence", {}) or {}
    out_file = (
        Path(output_path)
        if output_path is not None
        else ROOT_DIR / str(p2.get("frozen_stc_path", "experiments/stc_best_val_frozen.json"))
    )

    by_stratum: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    for job in jobs:
        sfile = job.run_dir(run_root) / "summary.json"
        if not sfile.is_file():
            missing.append(str(sfile))
            continue
        summary = json.loads(sfile.read_text(encoding="utf-8"))
        if summary.get("final_test_score") is not None:
            raise ValueError(f"Selection run {sfile} leaked Test evaluation!")
        key = f"{job.dataset}|{job.track}"
        by_stratum.setdefault(key, []).append(
            {
                "dataset": job.dataset,
                "track": job.track,
                "alpha": job.alpha,
                "ratio": job.ratio,
                "bit_width": job.bit_width,
                "arm_tag": job.arm_tag,
                "final_val_score": float(summary["final_val_score"]),
                "total_sim_bytes": int(summary["total_sim_bytes"]),
                "no_update_rate": float(summary.get("no_update_rate", 0.0)),
            }
        )

    if missing and not allow_partial:
        raise FileNotFoundError(
            f"Cannot freeze stc_best_val: {len(missing)} selector summaries missing (first: {missing[0]})"
        )

    selected: dict[str, dict[str, Any]] = {}
    by_dataset_track: dict[str, dict[str, dict[str, Any]]] = {}
    for key, cands in sorted(by_stratum.items()):
        best = max(
            cands,
            key=lambda r: (
                round(float(r["final_val_score"]), 12),
                -int(r["total_sim_bytes"]),
                -int(r["bit_width"]),
                -float(r["ratio"]),
            ),
        )
        selected[key] = best
        by_dataset_track.setdefault(str(best["dataset"]), {})[str(best["track"])] = best

    payload = {
        "schema_version": STC_BEST_VAL_SCHEMA,
        "validation_only": True,
        "outer_split_seed": 13,
        "seed": 13,
        "csi_sigma": float(p2.get("csi_sigma", 0.20)),
        "csi_backoff": float(p2.get("csi_backoff", 0.90)),
        "enforce_energy_cap": True,
        "protocol_sha256": protocol_sha256(cfg),
        "selected": selected,
        "by_dataset_track": by_dataset_track,
        "candidates": by_stratum,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-Test Validation selector for stc_best_val")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "p2_evidence.yaml"))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.data_root:
        cfg["paths"]["data_root"] = str(args.data_root)
    if args.run_root:
        cfg["paths"]["run_root"] = str(args.run_root)

    if not args.select_only:
        res = run_stc_selector(
            cfg,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            download_public=args.download_public,
            skip_missing_datasets=args.skip_missing_datasets,
        )
        print(f"[stc_best_val] Sweep summary: {res}", flush=True)

    if args.select_only or args.num_shards == 1:
        frozen = freeze_stc_best_val(cfg, output_path=args.output, allow_partial=args.allow_partial)
        print(
            f"[stc_best_val] Froze {len(frozen['selected'])} strata -> {args.output or 'experiments/stc_best_val_frozen.json'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
