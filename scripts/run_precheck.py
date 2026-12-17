"""Fast Stage-1 pre-Pilot-v6 validation calibration & compact-model check (Validation-only)."""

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
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, load_dataset_bundle  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.models import build_model, count_parameters  # noqa: E402
from heterocomp.runtime.kaggle import TimeBudgetGuard, is_run_complete, shard_jobs  # noqa: E402
from run_pilot_v6 import (  # noqa: E402
    _evaluate_run,
    _matched_bytes_compare,
    _read_jsonl,
    _stratum_key,
    compute_target_from_ref,
)

LAMBDA_SWEEP: tuple[float, ...] = (5.0, 10.0, 20.0, 35.0)
BASELINES: tuple[str, ...] = ("stc_capped_gr", "stc_capped_gr_10", "topk2_capped_gr_05")


@dataclass(frozen=True)
class PrecheckJob:
    """One validation-only Stage-1 precheck FL run."""

    group: str
    track: str
    alpha: float | None
    dataset: str
    method: str
    label: str
    lambda_rd: float
    csi_sigma: float
    csi_backoff: float
    staleness_decay: float = 0.9
    seed: int = 13

    def run_dir(self, run_root: str | Path) -> Path:
        tag = f"{self.track}_alpha{self.alpha}" if self.alpha is not None else self.track
        return (
            Path(run_root)
            / "precheck"
            / self.group
            / f"sigma_{self.csi_sigma:.2f}_beta_{self.csi_backoff:.2f}"
            / tag
            / self.dataset
            / self.label
            / f"seed_{self.seed}"
        )


def build_precheck_jobs(cfg: dict[str, Any]) -> list[PrecheckJob]:
    """Return the fixed Stage-1 precheck matrix (Validation-only, seed=13)."""
    seed = int(cfg["pilot_v6"]["seed"])
    jobs: list[PrecheckJob] = []

    # Group 1: Noisy CSI (sigma=0.20, backoff=0.85) across all 3 Track A + UCI-HAR Track B
    noisy_strata: list[tuple[str, float | None, str]] = [
        ("track_a", None, "uci_har"),
        ("track_a", None, "wisdm"),
        ("track_a", None, "edge_iiot"),
        ("track_b", 0.1, "uci_har"),
    ]
    for track, alpha, ds in noisy_strata:
        for base in BASELINES:
            jobs.append(
                PrecheckJob(
                    group="lambda_csi",
                    track=track,
                    alpha=alpha,
                    dataset=ds,
                    method=base,
                    label=base,
                    lambda_rd=0.0,
                    csi_sigma=0.20,
                    csi_backoff=0.85,
                    seed=seed,
                )
            )
        for lam in LAMBDA_SWEEP:
            jobs.append(
                PrecheckJob(
                    group="lambda_csi",
                    track=track,
                    alpha=alpha,
                    dataset=ds,
                    method="heterocomp",
                    label=f"heterocomp_lam{int(lam)}",
                    lambda_rd=lam,
                    csi_sigma=0.20,
                    csi_backoff=0.85,
                    seed=seed,
                )
            )

    # Group 2: Oracle CSI (sigma=0.0, backoff=1.0) on UCI-HAR Track A & Track B
    for track, alpha in (("track_a", None), ("track_b", 0.1)):
        for base in BASELINES:
            jobs.append(
                PrecheckJob(
                    group="lambda_oracle",
                    track=track,
                    alpha=alpha,
                    dataset="uci_har",
                    method=base,
                    label=base,
                    lambda_rd=0.0,
                    csi_sigma=0.0,
                    csi_backoff=1.0,
                    seed=seed,
                )
            )
        for lam in LAMBDA_SWEEP:
            jobs.append(
                PrecheckJob(
                    group="lambda_oracle",
                    track=track,
                    alpha=alpha,
                    dataset="uci_har",
                    method="heterocomp",
                    label=f"heterocomp_lam{int(lam)}",
                    lambda_rd=lam,
                    csi_sigma=0.0,
                    csi_backoff=1.0,
                    seed=seed,
                )
            )

    # Group 3: Staleness decay 1.0 vs 0.9 check on UCI-HAR under sigma=0.20, backoff=0.85
    for track, alpha in (("track_a", None), ("track_b", 0.1)):
        jobs.append(
            PrecheckJob(
                group="decay_check",
                track=track,
                alpha=alpha,
                dataset="uci_har",
                method="heterocomp",
                label="heterocomp_lam10_decay10",
                lambda_rd=10.0,
                csi_sigma=0.20,
                csi_backoff=0.85,
                staleness_decay=1.0,
                seed=seed,
            )
        )

    return jobs


def _tier1_energy_stats(run_dir: Path) -> tuple[float | None, float | None]:
    rows = _read_jsonl(run_dir / "client_metrics.jsonl")
    t1 = [float(r["sim_energy_j"]) for r in rows if r.get("tier") == "tier1_esp32s3"]
    if not t1:
        return None, None
    return sum(t1) / len(t1), max(t1)


def _arm_share_str(summary: dict[str, Any]) -> str:
    counts = summary.get("arm_counts", {}) or {}
    total = max(1, sum(int(v) for v in counts.values()))
    parts = [
        ("d1", int(counts.get("dense_1b", 0))),
        ("d2", int(counts.get("dense_2b", 0))),
        ("sp1", int(counts.get("sp_1b", 0))),
        ("sp2", int(counts.get("sp_2b", 0))),
        ("sp4", int(counts.get("sp_4b", 0))),
        ("no", int(counts.get("no_update", 0))),
    ]
    return " / ".join(f"{name}:{100.0 * val / total:.0f}%" for name, val in parts if val > 0) or "-"


def run_precheck_anchors(
    cfg: dict[str, Any], *, download_public: bool = False
) -> dict[str, Any]:
    """Run zero-miss fedavg_ref anchors on all 6 strata and verify compact models."""
    root = Path(cfg["paths"]["run_root"])
    seed = int(cfg["pilot_v6"]["seed"])
    anchor_file = root / "precheck" / "precheck_targets.json"
    anchors: dict[str, Any] = {}
    if anchor_file.is_file():
        anchors = json.loads(anchor_file.read_text(encoding="utf-8")).get("anchors", {})

    bundles: dict[str, DatasetBundle] = {}
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        for track, alpha in (("track_a", None), ("track_b", 0.1)):
            key = _stratum_key(track, alpha, ds)
            if key in anchors:
                print(f"[precheck-anchors] Exists, skipping {key} (tau={anchors[key]['tau']:.4f})")
                continue
            if ds not in bundles:
                bundles[ds] = load_dataset_bundle(ds, cfg, seed=seed, download=download_public)
            ref_dir = (
                root
                / "precheck"
                / "anchors"
                / (f"{track}_alpha{alpha}" if alpha is not None else track)
                / ds
                / "fedavg_ref"
                / f"seed_{seed}"
            )
            if not is_run_complete(ref_dir):
                run_fl_experiment(
                    cfg=copy.deepcopy(cfg),
                    bundle=bundles[ds],
                    track=track,
                    method="fedavg_ref",
                    seed=seed,
                    run_dir=ref_dir,
                    alpha=alpha,
                    radio_speed="100kbps_tight",
                    skip_test_eval=True,
                )
            rows = _read_jsonl(ref_dir / "round_metrics.jsonl")
            a_ref, tau = compute_target_from_ref(rows, ds)
            tail = [float(r["val_score"]) for r in rows[-10:]]
            r8_ema = float(rows[7]["ema_score"]) if len(rows) >= 8 else float(rows[-1]["ema_score"])
            e_mean, e_max = _tier1_energy_stats(ref_dir)
            anchors[key] = {
                "track": track,
                "alpha": alpha,
                "dataset": ds,
                "params": count_parameters(build_model(ds)),
                "final_val_ema": float(rows[-1]["ema_score"]),
                "round8_val_ema": r8_ema,
                "tail10_min": min(tail),
                "tail10_mean": a_ref,
                "tau": tau,
                "tier1_energy_mean_j": e_mean,
                "tier1_energy_max_j": e_max,
                "run_dir": str(ref_dir),
            }
            anchor_file.parent.mkdir(parents=True, exist_ok=True)
            anchor_file.write_text(json.dumps({"anchors": anchors}, indent=2), encoding="utf-8")
            print(
                f"[precheck-anchors] {key}: final_ema={anchors[key]['final_val_ema']:.4f}, "
                f"r8={r8_ema:.4f}, tau={tau:.4f}, t1_e={e_mean:.3f}J/{e_max:.3f}J"
            )
    return {"anchors": anchors}


def run_precheck_jobs(
    cfg: dict[str, Any],
    *,
    num_shards: int = 1,
    shard_index: int = 0,
    download_public: bool = False,
) -> dict[str, int]:
    """Run one shard of the Stage-1 precheck matrix with auto-resume."""
    root = Path(cfg["paths"]["run_root"])
    jobs = shard_jobs(build_precheck_jobs(cfg), num_shards=num_shards, shard_index=shard_index)
    guard = TimeBudgetGuard(max_hours=float(cfg.get("kaggle", {}).get("session_budget_hours", 11.5)))
    print(f"[precheck-run] Shard {shard_index}/{num_shards}: {len(jobs)} jobs")

    cache: dict[str, DatasetBundle] = {}
    stats = {"total": len(jobs), "skipped_complete": 0, "executed": 0, "stopped_budget": 0}
    for job in jobs:
        if not guard.can_start_next():
            stats["stopped_budget"] += 1
            break
        rdir = job.run_dir(root)
        if is_run_complete(rdir):
            stats["skipped_complete"] += 1
            continue
        if job.dataset not in cache:
            cache[job.dataset] = load_dataset_bundle(
                job.dataset, cfg, seed=job.seed, download=download_public
            )
        run_cfg = copy.deepcopy(cfg)
        run_cfg["compression"]["residual_staleness_decay"] = float(job.staleness_decay)
        summary = run_fl_experiment(
            cfg=run_cfg,
            bundle=cache[job.dataset],
            track=job.track,
            method=job.method,
            seed=job.seed,
            run_dir=rdir,
            alpha=job.alpha,
            radio_speed="100kbps_tight",
            lambda_rd=job.lambda_rd,
            csi_error_model="gaussian_log_normal",
            csi_error_sigma=job.csi_sigma,
            csi_backoff_factor=job.csi_backoff,
            skip_test_eval=True,
        )
        stats["executed"] += 1
        print(
            f"[Done] {job.group}/{job.dataset}/{job.track}/{job.label} -> "
            f"val_ema={summary['final_val_score']:.4f}, kb={summary['total_sim_bytes']/1024:.1f}, "
            f"miss={summary['deadline_miss_rate']*100:.2f}%"
        )
    print("[precheck-run] Summary:", stats)
    return stats


def generate_precheck_report(
    cfg: dict[str, Any],
    *,
    output_md: Path,
    output_json: Path,
) -> dict[str, Any]:
    """Build copy-pasteable Markdown + JSON report from completed precheck runs."""
    root = Path(cfg["paths"]["run_root"])
    anchor_file = root / "precheck" / "precheck_targets.json"
    anchors = (
        json.loads(anchor_file.read_text(encoding="utf-8")).get("anchors", {})
        if anchor_file.is_file()
        else {}
    )
    jobs = build_precheck_jobs(cfg)

    lines = [
        "# Stage 1 Compact-Model Precheck Report (`seed=13`, Validation-Only, `100kbps_tight`, `200r`)",
        "",
        "## 1. Compact-Model `fedavg_ref` Anchors & Tier-1 Energy Verification",
        "",
        "| Dataset | Track | Params | Final Val EMA | R8 Val EMA | Tail10 Min/Mean | Frozen `tau` | Tier-1 Energy Mean / Max (J) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        for track, alpha in (("track_a", None), ("track_b", 0.1)):
            key = _stratum_key(track, alpha, ds)
            a = anchors.get(key)
            t_lbl = "Track A" if alpha is None else "Track B (0.1)"
            if a is None:
                lines.append(f"| `{ds}` | {t_lbl} | - | MISSING | - | - | - | - |")
                continue
            em = "-" if a.get("tier1_energy_mean_j") is None else f"{a['tier1_energy_mean_j']:.3f}"
            ex = "-" if a.get("tier1_energy_max_j") is None else f"{a['tier1_energy_max_j']:.3f}"
            lines.append(
                f"| `{ds}` | {t_lbl} | {a['params']} | {a['final_val_ema']:.4f} | "
                f"{a['round8_val_ema']:.4f} | {a['tail10_min']:.4f} / {a['tail10_mean']:.4f} | "
                f"{a['tau']:.4f} | {em} / {ex} |"
            )

    lines.extend(
        [
            "",
            "## 2. `lambda_rd` Sweep vs. Strong Baselines (`stc_capped_gr`, `stc_capped_gr_10`, `topk2_capped_gr_05`)",
            "",
        ]
    )

    by_group_stratum: dict[tuple[str, str, float | None, str, float, float], dict[str, Path]] = {}
    for j in jobs:
        if j.group not in ("lambda_csi", "lambda_oracle"):
            continue
        k = (j.group, j.track, j.alpha, j.dataset, j.csi_sigma, j.csi_backoff)
        by_group_stratum.setdefault(k, {})[j.label] = j.run_dir(root)

    records: list[dict[str, Any]] = []
    for (group, track, alpha, ds, sigma, beta), dirs in by_group_stratum.items():
        tau_entry = anchors.get(_stratum_key(track, alpha, ds))
        tau = None if tau_entry is None else float(tau_entry["tau"])
        t_lbl = "Track A" if alpha is None else "Track B (0.1)"
        lines.extend(
            [
                f"### `{ds}` | {t_lbl} | CSI `(sigma={sigma:.2f}, beta={beta:.2f})` (`tau={tau}`)",
                "",
                "| Method | Final Val EMA | Best Val EMA | `b2t` (KB) | Total KB | Miss % | T1 Energy Mean/Max (J) | vs `stc_05` @ Common Budget | vs `stc_10` @ Common Budget | vs `topk2_05` @ Common Budget | Arm Share |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        ordered = [*BASELINES, *(f"heterocomp_lam{int(lam)}" for lam in LAMBDA_SWEEP)]
        for lbl in ordered:
            rdir = dirs.get(lbl)
            if rdir is None or not is_run_complete(rdir):
                lines.append(f"| `{lbl}` | MISSING | - | - | - | - | - | - | - | - | - |")
                continue
            ev = _evaluate_run(rdir, tau)
            assert ev is not None
            summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            em, ex = _tier1_energy_stats(rdir)
            e_str = "-" if em is None or ex is None else f"{em:.2f} / {ex:.2f}"
            b2t_str = "NR" if ev["bytes_to_target_kb"] is None else f"{ev['bytes_to_target_kb']:.1f}"
            comps = []
            for base in BASELINES:
                if lbl == base:
                    comps.append("ref")
                    continue
                bdir = dirs.get(base)
                mb = None if bdir is None else _matched_bytes_compare(rdir, bdir)
                if mb is None:
                    comps.append("-")
                else:
                    comps.append(
                        f"{mb['candidate_ema_at_budget']:.4f} vs {mb['baseline_ema_at_budget']:.4f} "
                        f"({mb['delta_ema']:+.4f}, {mb['matched_budget_kb']:.0f}KB)"
                    )
            lines.append(
                f"| `{lbl}` | {ev['final_val_score']:.4f} | {ev['best_score']:.4f} | {b2t_str} | "
                f"{ev['total_kb']:.1f} | {ev['miss_pct']:.2f}% | {e_str} | "
                f"{comps[0]} | {comps[1]} | {comps[2]} | `{_arm_share_str(summary)}` |"
            )
            records.append(
                {
                    "group": group,
                    "track": track,
                    "alpha": alpha,
                    "dataset": ds,
                    "label": lbl,
                    "csi_sigma": sigma,
                    "csi_backoff": beta,
                    **ev,
                }
            )
        lines.append("")

    lines.extend(
        [
            "## 3. `residual_staleness_decay` Check (`1.0` vs. `0.9`, `UCI-HAR`, `sigma=0.20, beta=0.85, lam=10`)",
            "",
            "| Track | Decay | Final Val EMA | `b2t` (KB) | Total KB | Miss % | Arm Share |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for track, alpha in (("track_a", None), ("track_b", 0.1)):
        tau_entry = anchors.get(_stratum_key(track, alpha, "uci_har"))
        tau = None if tau_entry is None else float(tau_entry["tau"])
        t_lbl = "Track A" if alpha is None else "Track B (0.1)"
        pair = [
            j
            for j in jobs
            if (j.group == "decay_check" or j.label == "heterocomp_lam10")
            and j.track == track
            and j.alpha == alpha
            and j.dataset == "uci_har"
            and j.csi_sigma == 0.20
            and j.csi_backoff == 0.85
        ]
        for j in sorted(pair, key=lambda x: x.staleness_decay):
            rdir = j.run_dir(root)
            if not is_run_complete(rdir):
                lines.append(f"| {t_lbl} | {j.staleness_decay} | MISSING | - | - | - | - |")
                continue
            ev = _evaluate_run(rdir, tau)
            assert ev is not None
            summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            b2t_str = "NR" if ev["bytes_to_target_kb"] is None else f"{ev['bytes_to_target_kb']:.1f}"
            lines.append(
                f"| {t_lbl} | {j.staleness_decay:.1f} | {ev['final_val_score']:.4f} | {b2t_str} | "
                f"{ev['total_kb']:.1f} | {ev['miss_pct']:.2f}% | `{_arm_share_str(summary)}` |"
            )

    md_text = "\n".join(lines) + "\n"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(md_text, encoding="utf-8")
    payload = {"anchors": anchors, "runs": records}
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[precheck-report] Wrote {output_md} and {output_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 pre-Pilot-v6 validation precheck")
    parser.add_argument("--config", default="configs/pilot_v6.yaml")
    parser.add_argument("--stage", choices=("anchors", "run", "report"), required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--output-report", default="precheck_report.md")
    parser.add_argument("--output-json", default="precheck_report.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage == "anchors":
        run_precheck_anchors(cfg, download_public=args.download_public)
    elif args.stage == "run":
        run_precheck_jobs(
            cfg,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            download_public=args.download_public,
        )
    else:
        generate_precheck_report(
            cfg,
            output_md=Path(args.output_report),
            output_json=Path(args.output_json),
        )


if __name__ == "__main__":
    main()
