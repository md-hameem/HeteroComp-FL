"""Validation-only Bake-Off v2 runner: stc_capped_gr vs topk2_capped_gr vs unified_rd_v2."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, load_dataset_bundle  # noqa: E402
from heterocomp.eval.metrics import evaluate_target_censoring  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.runtime.kaggle import TimeBudgetGuard, is_run_complete, shard_jobs  # noqa: E402

BAKEOFF_V2_DATASETS = ("uci_har", "wisdm", "edge_iiot")
BAKEOFF_V2_TRACKS: tuple[tuple[str, float | None], ...] = (
    ("track_a", None),
    ("track_b", 0.1),
)

# Exact frozen zero-miss fedavg_ref validation targets anchored in bakeoff_v1 (experiments/BAKEOFF_V1_REPORT.md)
FROZEN_BAKEOFF_V1_TAUS: dict[tuple[str, float | None, str], float] = {
    ("track_a", None, "uci_har"): 0.9000,
    ("track_a", None, "wisdm"): 0.6080,
    ("track_a", None, "edge_iiot"): 0.3884,
    ("track_b", 0.1, "uci_har"): 0.3190,
    ("track_b", 0.1, "wisdm"): 0.5160,
    ("track_b", 0.1, "edge_iiot"): 0.3259,
}


@dataclass(frozen=True)
class BakeoffV2Spec:
    """Single Bake-Off v2 run specification."""

    label: str
    method: str
    lambda_rd: float = 2.0
    rate_est_error_frac: float = 0.0
    csi_backoff_factor: float = 1.0
    track: str = "track_a"
    alpha: float | None = None
    dataset: str = "uci_har"
    seed: int = 13
    radio_speed: str = "100kbps_tight"
    subdir: str = "main"

    def run_dir(self, run_root: Path) -> Path:
        tag = f"{self.track}_alpha{self.alpha}" if self.alpha is not None else self.track
        return (
            run_root
            / self.subdir
            / self.radio_speed
            / tag
            / self.dataset
            / self.label
            / f"seed_{self.seed}"
        )


def _v2_method_specs() -> list[tuple[str, str, float]]:
    return [
        ("stc_capped_gr", "stc_capped_gr", 0.0),
        ("topk2_capped_gr", "topk2_capped_gr", 0.0),
        ("unified_rd_v2_lam2", "unified_rd_controller", 2.0),
        ("unified_rd_v2_lam5", "unified_rd_controller", 5.0),
        ("unified_rd_v2_lam10", "unified_rd_controller", 10.0),
    ]


def build_v2_main_jobs(seed: int = 13, radio_speed: str = "100kbps_tight") -> list[BakeoffV2Spec]:
    jobs: list[BakeoffV2Spec] = []
    for track, alpha in BAKEOFF_V2_TRACKS:
        for ds in BAKEOFF_V2_DATASETS:
            for label, method, lam in _v2_method_specs():
                jobs.append(
                    BakeoffV2Spec(
                        label=label,
                        method=method,
                        lambda_rd=lam,
                        rate_est_error_frac=0.0,
                        csi_backoff_factor=1.0,
                        track=track,
                        alpha=alpha,
                        dataset=ds,
                        seed=seed,
                        radio_speed=radio_speed,
                        subdir="main",
                    )
                )
    return jobs


def build_v2_csi_jobs(seed: int = 13, radio_speed: str = "100kbps_tight") -> list[BakeoffV2Spec]:
    jobs: list[BakeoffV2Spec] = []
    for label, method, lam in _v2_method_specs():
        jobs.append(
            BakeoffV2Spec(
                label=f"{label}_csi15_bo85",
                method=method,
                lambda_rd=lam,
                rate_est_error_frac=0.15,
                csi_backoff_factor=0.85,
                track="track_a",
                alpha=None,
                dataset="uci_har",
                seed=seed,
                radio_speed=radio_speed,
                subdir="csi_noise_15pct_backoff85",
            )
        )
    return jobs


def _execute_jobs(
    cfg: dict[str, Any],
    jobs: list[BakeoffV2Spec],
    shard_index: int = 0,
    num_shards: int = 1,
    rounds: int = 120,
    download_public: bool = False,
    skip_missing_datasets: bool = False,
) -> dict[str, int]:
    if num_shards > 1:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // num_shards))

    run_cfg = copy.deepcopy(cfg)
    run_cfg["federated"]["server_rounds"] = int(rounds)
    run_root = Path(run_cfg["paths"]["run_root"])
    sharded = shard_jobs(jobs, shard_index=shard_index, num_shards=num_shards)
    print(f"[Bakeoff v2] Shard {shard_index}/{num_shards}: {len(sharded)}/{len(jobs)} jobs", flush=True)

    guard = TimeBudgetGuard(max_hours=float(run_cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    bundle_cache: dict[tuple[str, int], DatasetBundle | None] = {}
    stats = {"total": len(sharded), "skipped": 0, "executed": 0, "stopped_budget": 0}

    for spec in sharded:
        out_dir = spec.run_dir(run_root)
        if is_run_complete(out_dir):
            stats["skipped"] += 1
            continue
        if not guard.has_budget():
            stats["stopped_budget"] += 1
            print(f"[Bakeoff v2] Budget guard stopping with {guard.remaining_seconds() / 60:.1f}m left")
            break

        b_key = (spec.dataset, spec.seed)
        if b_key not in bundle_cache:
            try:
                bundle_cache[b_key] = load_dataset_bundle(
                    spec.dataset,
                    run_cfg,
                    seed=spec.seed,
                    download=download_public and spec.dataset != "edge_iiot",
                )
            except FileNotFoundError as exc:
                if skip_missing_datasets:
                    print(f"[Bakeoff v2] Skipping missing dataset {spec.dataset}: {exc}")
                    bundle_cache[b_key] = None
                else:
                    raise
        bundle = bundle_cache[b_key]
        if bundle is None:
            continue

        summary = run_fl_experiment(
            cfg=run_cfg,
            bundle=bundle,
            track=spec.track,
            method=spec.method,
            seed=spec.seed,
            run_dir=out_dir,
            alpha=spec.alpha,
            radio_speed=spec.radio_speed,
            lambda_rd=spec.lambda_rd,
            rate_est_error_frac=spec.rate_est_error_frac,
            csi_backoff_factor=spec.csi_backoff_factor,
            skip_test_eval=True,  # Strictly Validation-only: never evaluate or tune on Test!
        )
        summary["bakeoff_label"] = spec.label
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[Done] {spec.subdir}/{spec.track}/{spec.dataset}/{spec.label} -> "
            f"val_ema={summary['final_val_score']:.4f}, "
            f"kb={summary['total_sim_bytes'] / 1024:.1f}, "
            f"miss={summary['deadline_miss_rate'] * 100:.2f}%, "
            f"min_delta={summary['min_realized_delta']}",
            flush=True,
        )
        stats["executed"] += 1
    return stats


def _fmt_v2_arms(s: dict[str, Any]) -> str:
    return (
        f"{s.get('arm_dense_1b_pct', 0.0):.1f}/"
        f"{s.get('arm_dense_2b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_1b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_2b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_4b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_8b_pct', 0.0):.1f}/"
        f"{s.get('no_update_pct', 0.0):.1f}"
    )


def _eval_v2_run(run_dir: Path, tau: float) -> dict[str, Any] | None:
    s_path = run_dir / "summary.json"
    r_path = run_dir / "round_metrics.jsonl"
    if not s_path.is_file() or not r_path.is_file():
        return None
    s = json.loads(s_path.read_text(encoding="utf-8"))
    lines = [json.loads(ln) for ln in r_path.read_text(encoding="utf-8").splitlines() if ln]
    censor = evaluate_target_censoring(
        [float(ln["ema_score"]) for ln in lines],
        [int(ln["sim_cum_bytes"]) for ln in lines],
        target_score=tau,
        consecutive_required=2,
    )
    total_kb = float(s["total_sim_bytes"]) / 1024.0
    if censor["reached_target"] and censor["bytes_to_target"] is not None:
        b2t_str = f"{float(censor['bytes_to_target']) / 1024.0:.1f}"
        r2t_str = f"{int(censor['round_to_target'])}"
    else:
        b2t_str = f">{total_kb:.1f} (NR)"
        r2t_str = "NR"
    min_d = s.get("min_realized_delta")
    min_d_str = "—" if min_d is None else f"{float(min_d):.4f}"
    return {
        "reached": bool(censor["reached_target"]),
        "b2t_str": b2t_str,
        "r2t_str": r2t_str,
        "total_kb": total_kb,
        "val_ema": float(s["final_val_score"]),
        "miss_pct": float(s["deadline_miss_rate"]) * 100.0,
        "min_delta_str": min_d_str,
        "mean_energy_j": float(s.get("mean_sim_energy_j", 0.0)),
        "arms_str": _fmt_v2_arms(s),
    }


def generate_bakeoff_v2_report(
    cfg: dict[str, Any],
    seed: int = 13,
    radio_speed: str = "100kbps_tight",
    report_path: str | Path = "/kaggle/working/bakeoff_v2_report.md",
) -> str:
    """Compile Validation-only Bake-Off v2 tables (zero Test-split evaluation)."""
    run_root = Path(cfg["paths"]["run_root"])
    lines: list[str] = [
        "# HeteroComp-FL Validation Bake-Off v2 (`stc_capped_gr` vs `topk2_capped_gr` vs `unified_rd_v2`, `seed=13`)",
        "",
        "> **Strict Protocol:** Validation split ONLY (`skip_test_eval=True`). Uses exact frozen zero-miss `fedavg_ref` $\\tau_{d,\\alpha}$ targets anchored in `experiments/BAKEOFF_V1_REPORT.md`.",
        "",
        f"Arm breakdown format: `d1b / d2b / sp1 / sp2 / sp4 / sp8 / no` (% of client-rounds). Radio: `{radio_speed}`, `120` rounds.",
        "",
    ]

    for track, alpha in BAKEOFF_V2_TRACKS:
        alpha_tag = f"alpha={alpha}" if alpha is not None else "natural"
        lines.append(f"## `{track}` (`{alpha_tag}`)")
        lines.append("")
        lines.append(
            "| Dataset ($\\tau_{\\text{val}}$) | Method | Reached | `bytes_to_target` (KB) | `round_to_target` | Total KB | Val EMA | Miss % | `min_realized_delta` | Mean Energy (J) | Arms (`d1b/d2b/sp1/sp2/sp4/sp8/no`) |"
        )
        lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for ds in BAKEOFF_V2_DATASETS:
            tau = FROZEN_BAKEOFF_V1_TAUS[(track, alpha, ds)]
            for label, method, lam in _v2_method_specs():
                spec = BakeoffV2Spec(
                    label=label,
                    method=method,
                    lambda_rd=lam,
                    track=track,
                    alpha=alpha,
                    dataset=ds,
                    seed=seed,
                    radio_speed=radio_speed,
                    subdir="main",
                )
                ev = _eval_v2_run(spec.run_dir(run_root), tau)
                if ev is None:
                    continue
                lines.append(
                    f"| `{ds}` (`{tau:.4f}`) | `{label}` | {'Y' if ev['reached'] else 'N'} | "
                    f"{ev['b2t_str']} | {ev['r2t_str']} | {ev['total_kb']:.1f} | {ev['val_ema']:.4f} | "
                    f"{ev['miss_pct']:.2f} | {ev['min_delta_str']} | {ev['mean_energy_j']:.3f} | `{ev['arms_str']}` |"
                )
        lines.append("")

    # CSI Backoff Check (UCI-HAR track_a, ±15% CSI error with 0.85 safety backoff vs oracle 0% CSI)
    tau_uci = FROZEN_BAKEOFF_V1_TAUS[("track_a", None, "uci_har")]
    lines.append(
        f"## `±15%` CSI Noise Check with `0.85` Safety Backoff (`UCI-HAR`, `track_a`, `{radio_speed}`, $\\tau={tau_uci:.4f}$)"
    )
    lines.append("")
    lines.append(
        "| Method | CSI Mode | Reached | `bytes_to_target` (KB) | `round_to_target` | Total KB | Val EMA | Miss % | `min_realized_delta` | Mean Energy (J) | Arms (`d1b/d2b/sp1/sp2/sp4/sp8/no`) |"
    )
    lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for label, method, lam in _v2_method_specs():
        for csi_mode, subdir, r_label, err_f, bo_f in (
            ("Oracle (`±0%`, `bo=1.00`)", "main", label, 0.0, 1.0),
            ("Noisy (`±15%`, `bo=0.85`)", "csi_noise_15pct_backoff85", f"{label}_csi15_bo85", 0.15, 0.85),
        ):
            spec = BakeoffV2Spec(
                label=r_label,
                method=method,
                lambda_rd=lam,
                rate_est_error_frac=err_f,
                csi_backoff_factor=bo_f,
                track="track_a",
                alpha=None,
                dataset="uci_har",
                seed=seed,
                radio_speed=radio_speed,
                subdir=subdir,
            )
            ev = _eval_v2_run(spec.run_dir(run_root), tau_uci)
            if ev is None:
                continue
            lines.append(
                f"| `{label}` | {csi_mode} | {'Y' if ev['reached'] else 'N'} | "
                f"{ev['b2t_str']} | {ev['r2t_str']} | {ev['total_kb']:.1f} | {ev['val_ema']:.4f} | "
                f"{ev['miss_pct']:.2f} | {ev['min_delta_str']} | {ev['mean_energy_j']:.3f} | `{ev['arms_str']}` |"
            )
    lines.append("")

    content = "\n".join(lines)
    out_file = Path(report_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(content, encoding="utf-8")
    local_copy = run_root / out_file.name
    if local_copy.resolve() != out_file.resolve():
        local_copy.parent.mkdir(parents=True, exist_ok=True)
        local_copy.write_text(content, encoding="utf-8")
    print(f"[Report] Saved Bake-Off v2 report to {out_file} ({len(lines)} lines)", flush=True)
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Validation-only Bake-Off v2 on Kaggle/local.")
    parser.add_argument("--config", default="configs/kaggle.yaml")
    parser.add_argument("--stage", required=True, choices=["main", "csi_check", "report"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--radio-speed", default="100kbps_tight")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--report-path", default="/kaggle/working/bakeoff_v2_report.md")
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage == "main":
        jobs = build_v2_main_jobs(seed=args.seed, radio_speed=args.radio_speed)
        _execute_jobs(
            cfg,
            jobs,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            rounds=args.rounds,
            download_public=args.download_public,
            skip_missing_datasets=args.skip_missing_datasets,
        )
    elif args.stage == "csi_check":
        jobs = build_v2_csi_jobs(seed=args.seed, radio_speed=args.radio_speed)
        _execute_jobs(
            cfg,
            jobs,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            rounds=args.rounds,
            download_public=args.download_public,
            skip_missing_datasets=args.skip_missing_datasets,
        )
    elif args.stage == "report":
        generate_bakeoff_v2_report(
            cfg,
            seed=args.seed,
            radio_speed=args.radio_speed,
            report_path=args.report_path,
        )


if __name__ == "__main__":
    main()
