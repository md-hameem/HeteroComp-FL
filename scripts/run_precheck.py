"""Fast Stage-1B pre-Pilot-v6 validation calibration & compact-model check (Validation-only)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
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

LAMBDA_SWEEP_FINE: tuple[float, ...] = (24.0, 28.0, 32.0)
BASELINES_FINE: tuple[str, ...] = ("stc_capped_gr_02", "stc_capped_gr", "topk2_capped_gr_05")
BASELINE_COL_LABELS: dict[str, str] = {
    "stc_capped_gr_02": "stc_02",
    "stc_capped_gr": "stc_05",
    "topk2_capped_gr_05": "topk2_05",
}
MODEL_DIMS: dict[str, int] = {"uci_har": 19238, "wisdm": 11218, "edge_iiot": 15247}

# Deterministic Stage-1A fedavg_ref anchors (seed=13, 200r, 100kbps_tight) for unchanged wisdm/edge_iiot.
REUSED_STAGE1A_ANCHORS: dict[str, dict[str, Any]] = {
    "track_a|alpha=natural|wisdm": {
        "track": "track_a",
        "alpha": None,
        "dataset": "wisdm",
        "lr": 0.02,
        "params": 11218,
        "final_val_ema": 0.5807863523157952,
        "round8_val_ema": 0.2845491575325221,
        "tail10_min": 0.5520352496852706,
        "tail10_mean": 0.5769618128409568,
        "tau": 0.566,
        "tier1_energy_mean_j": 14.06353775919637,
        "tier1_energy_max_j": 182.4688,
        "source": "reused_stage1a_verified",
    },
    "track_b|alpha=0.1|wisdm": {
        "track": "track_b",
        "alpha": 0.1,
        "dataset": "wisdm",
        "lr": 0.02,
        "params": 11218,
        "final_val_ema": 0.4624126017089024,
        "round8_val_ema": 0.1370041908938313,
        "tail10_min": 0.3831305077633235,
        "tail10_mean": 0.45675618967687787,
        "tau": 0.446,
        "tier1_energy_mean_j": 14.269253478849896,
        "tier1_energy_max_j": 182.4688,
        "source": "reused_stage1a_verified",
    },
    "track_a|alpha=natural|edge_iiot": {
        "track": "track_a",
        "alpha": None,
        "dataset": "edge_iiot",
        "lr": 0.05,
        "params": 15247,
        "final_val_ema": 0.41558864565691156,
        "round8_val_ema": 0.25870173766355176,
        "tail10_min": 0.4042203875011404,
        "tail10_mean": 0.416688288810975,
        "tau": 0.3967,
        "tier1_energy_mean_j": 18.52029706797075,
        "tier1_energy_max_j": 244.5184,
        "source": "reused_stage1a_verified",
    },
    "track_b|alpha=0.1|edge_iiot": {
        "track": "track_b",
        "alpha": 0.1,
        "dataset": "edge_iiot",
        "lr": 0.05,
        "params": 15247,
        "final_val_ema": 0.3790257379562613,
        "round8_val_ema": 0.17095153668828844,
        "tail10_min": 0.3378806852679989,
        "tail10_mean": 0.3750469547561657,
        "tau": 0.355,
        "tier1_energy_mean_j": 15.973708961154992,
        "tier1_energy_max_j": 244.5184,
        "source": "reused_stage1a_verified",
    },
}


@dataclass(frozen=True)
class PrecheckJob:
    """One validation-only Stage-1B precheck FL run."""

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
            / "precheck_v2"
            / self.group
            / f"sigma_{self.csi_sigma:.2f}_beta_{self.csi_backoff:.2f}"
            / tag
            / self.dataset
            / self.label
            / f"seed_{self.seed}"
        )


def build_precheck_jobs(cfg: dict[str, Any], *, mode: str = "fine") -> list[PrecheckJob]:
    """Return Stage-1B precheck jobs (default ``fine``: 36 jobs across 6 regimes)."""
    if mode != "fine":
        raise ValueError(f"Unsupported precheck mode: {mode!r}; expected 'fine'")
    seed = int(cfg["pilot_v6"]["seed"])
    jobs: list[PrecheckJob] = []
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        for track, alpha in (("track_a", None), ("track_b", 0.1)):
            for base in BASELINES_FINE:
                jobs.append(
                    PrecheckJob(
                        group="fine_csi",
                        track=track,
                        alpha=alpha,
                        dataset=ds,
                        method=base,
                        label=base,
                        lambda_rd=0.0,
                        csi_sigma=0.20,
                        csi_backoff=0.85,
                        staleness_decay=0.9,
                        seed=seed,
                    )
                )
            for lam in LAMBDA_SWEEP_FINE:
                jobs.append(
                    PrecheckJob(
                        group="fine_csi",
                        track=track,
                        alpha=alpha,
                        dataset=ds,
                        method="heterocomp",
                        label=f"heterocomp_lam{int(lam)}",
                        lambda_rd=lam,
                        csi_sigma=0.20,
                        csi_backoff=0.85,
                        staleness_decay=0.9,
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


def format_arm_share(
    summary: dict[str, Any],
    run_dir: Path | None = None,
) -> str:
    """Format exact arm mix and mean active k/d % from ``summary.json`` and ``client_metrics.jsonl``."""
    dataset = str(summary.get("dataset", ""))
    d_dim = MODEL_DIMS.get(dataset, 0)
    mean_kd_pct: float | None = None
    top_rb: list[str] = []

    client_path = None if run_dir is None else run_dir / "client_metrics.jsonl"
    if client_path is not None and client_path.is_file():
        rows = _read_jsonl(client_path)
        if rows:
            arm_counter: Counter[str] = Counter()
            kd_vals: list[float] = []
            rb_counter: Counter[str] = Counter()
            for r in rows:
                arm = str(r.get("arm_name") or ("no_update" if not r.get("valid_update") else "other"))
                arm_counter[arm] += 1
                if r.get("valid_update") and d_dim > 0:
                    k_val = int(r.get("k", 0))
                    b_val = int(r.get("bit_width", 0))
                    kd = 100.0 * k_val / d_dim
                    kd_vals.append(kd)
                    rb_counter[f"{round(kd):d}%-{b_val}b"] += 1
            total = max(1, len(rows))
            ordered_arms = (
                "dense_1b",
                "dense_2b",
                "sp_1b",
                "sp_2b",
                "sp_4b",
                "sp_8b",
                "stc_1b",
                "no_update",
            )
            parts = [
                f"{arm}:{100.0 * arm_counter[arm] / total:.1f}%"
                for arm in ordered_arms
                if arm_counter.get(arm, 0) > 0
            ]
            if kd_vals:
                mean_kd_pct = sum(kd_vals) / len(kd_vals)
                top_rb = [
                    f"{tag}:{100.0 * cnt / len(kd_vals):.0f}%"
                    for tag, cnt in rb_counter.most_common(3)
                ]
            if parts:
                base_str = " ".join(parts)
                if mean_kd_pct is not None:
                    rb_str = f" [{' '.join(top_rb)}]" if top_rb else ""
                    return f"{base_str} (k/d={mean_kd_pct:.1f}%{rb_str})"
                return base_str

    # Fallback directly onto runner.py summary.json percentage fields
    arm_fields = (
        ("dense_1b", float(summary.get("arm_dense_1b_pct", 0.0))),
        ("dense_2b", float(summary.get("arm_dense_2b_pct", 0.0))),
        ("sp_1b", float(summary.get("arm_sp_1b_pct", 0.0))),
        ("sp_2b", float(summary.get("arm_sp_2b_pct", 0.0))),
        ("sp_4b", float(summary.get("arm_sp_4b_pct", 0.0))),
        ("sp_8b", float(summary.get("arm_sp_8b_pct", 0.0))),
        ("stc_1b", float(summary.get("arm_stc_1b_pct", 0.0))),
        ("no_update", float(summary.get("arm_no_update_pct", 0.0))),
    )
    parts = [f"{name}:{pct:.1f}%" for name, pct in arm_fields if pct > 0.0]
    if not parts:
        bit_fields = (
            ("1b", float(summary.get("bit_1_pct", 0.0))),
            ("2b", float(summary.get("bit_2_pct", 0.0))),
            ("4b", float(summary.get("bit_4_pct", 0.0))),
            ("8b", float(summary.get("bit_8_pct", 0.0))),
            ("no", float(summary.get("no_update_pct", 0.0))),
        )
        parts = [f"{name}:{pct:.1f}%" for name, pct in bit_fields if pct > 0.0]

    # Estimate mean k/d from summary totals when client_metrics.jsonl is absent
    accepted = int(summary.get("sparse_accepted_updates", 0))
    sel_total = int(summary.get("accepted_conv_selected_params", 0)) + int(
        summary.get("accepted_fc_selected_params", 0)
    )
    if accepted > 0 and d_dim > 0 and sel_total > 0:
        kd_est = 100.0 * sel_total / (accepted * d_dim)
        if parts:
            return f"{' '.join(parts)} (k/d={kd_est:.1f}%)"
    return " ".join(parts) if parts else "n/a"


def run_precheck_anchors(
    cfg: dict[str, Any],
    *,
    download_public: bool = False,
    recompute_all: bool = False,
) -> dict[str, Any]:
    """Compute fresh `uci_har` (`lr=0.02`) anchors and reuse verified `wisdm`/`edge_iiot` anchors."""
    root = Path(cfg["paths"]["run_root"])
    seed = int(cfg["pilot_v6"]["seed"])
    anchor_file = root / "precheck_v2" / "precheck_targets.json"
    anchors: dict[str, Any] = {}
    if anchor_file.is_file():
        anchors = json.loads(anchor_file.read_text(encoding="utf-8")).get("anchors", {})

    bundles: dict[str, DatasetBundle] = {}
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        ds_lr = float(cfg["federated"]["dataset_lr"][ds])
        for track, alpha in (("track_a", None), ("track_b", 0.1)):
            key = _stratum_key(track, alpha, ds)
            existing = anchors.get(key)
            if existing is not None and float(existing.get("lr", -1.0)) == ds_lr:
                print(f"[precheck-anchors] Exists, skipping {key} (lr={ds_lr}, tau={existing['tau']:.4f})")
                continue
            if not recompute_all and ds in ("wisdm", "edge_iiot") and key in REUSED_STAGE1A_ANCHORS:
                reused = REUSED_STAGE1A_ANCHORS[key]
                if float(reused["lr"]) == ds_lr:
                    anchors[key] = copy.deepcopy(reused)
                    anchor_file.parent.mkdir(parents=True, exist_ok=True)
                    anchor_file.write_text(json.dumps({"anchors": anchors}, indent=2), encoding="utf-8")
                    print(
                        f"[precheck-anchors] Reused verified Stage-1A {key} "
                        f"(lr={ds_lr}, tau={reused['tau']:.4f})"
                    )
                    continue

            if ds not in bundles:
                bundles[ds] = load_dataset_bundle(ds, cfg, seed=seed, download=download_public)
            ref_dir = (
                root
                / "precheck_v2"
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
                "lr": ds_lr,
                "params": count_parameters(build_model(ds)),
                "final_val_ema": float(rows[-1]["ema_score"]),
                "round8_val_ema": r8_ema,
                "tail10_min": min(tail),
                "tail10_mean": a_ref,
                "tau": tau,
                "tier1_energy_mean_j": e_mean,
                "tier1_energy_max_j": e_max,
                "run_dir": str(ref_dir),
                "source": "fresh_stage1b",
            }
            anchor_file.parent.mkdir(parents=True, exist_ok=True)
            anchor_file.write_text(json.dumps({"anchors": anchors}, indent=2), encoding="utf-8")
            print(
                f"[precheck-anchors] {key} (lr={ds_lr}): final_ema={anchors[key]['final_val_ema']:.4f}, "
                f"r8={r8_ema:.4f}, tau={tau:.4f}"
            )
    return {"anchors": anchors}


def run_precheck_jobs(
    cfg: dict[str, Any],
    *,
    num_shards: int = 1,
    shard_index: int = 0,
    download_public: bool = False,
    mode: str = "fine",
) -> dict[str, int]:
    """Run one shard of the Stage-1B precheck matrix with auto-resume."""
    root = Path(cfg["paths"]["run_root"])
    jobs = shard_jobs(build_precheck_jobs(cfg, mode=mode), num_shards=num_shards, shard_index=shard_index)
    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    print(f"[precheck-run] mode={mode} Shard {shard_index}/{num_shards}: {len(jobs)} jobs")

    cache: dict[str, DatasetBundle] = {}
    stats = {"total": len(jobs), "skipped_complete": 0, "executed": 0, "stopped_budget": 0}
    for job in jobs:
        if not guard.has_budget():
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
            f"[Done] {job.dataset}/{job.track}/{job.label} -> "
            f"val_ema={summary['final_val_score']:.4f}, kb={summary['total_sim_bytes']/1024:.1f}, "
            f"miss={summary['deadline_miss_rate']*100:.2f}%, arms={format_arm_share(summary, rdir)}"
        )
    print("[precheck-run] Summary:", stats)
    return stats


def generate_precheck_report(
    cfg: dict[str, Any],
    *,
    output_md: Path,
    output_json: Path,
    mode: str = "fine",
) -> dict[str, Any]:
    """Build copy-pasteable Markdown + JSON report from completed Stage-1B precheck runs."""
    root = Path(cfg["paths"]["run_root"])
    anchor_file = root / "precheck_v2" / "precheck_targets.json"
    anchors = (
        json.loads(anchor_file.read_text(encoding="utf-8")).get("anchors", {})
        if anchor_file.is_file()
        else {}
    )
    jobs = build_precheck_jobs(cfg, mode=mode)

    lines = [
        "# Stage 1B Compact-Model Precheck Report (`seed=13`, Validation-Only, `100kbps_tight`, `200r`, `sigma=0.20, beta=0.85`)",
        "",
        "## 1. Compact-Model `fedavg_ref` Anchors (`uci_har lr=0.02`, `wisdm lr=0.02`, `edge_iiot lr=0.05`)",
        "",
        "| Dataset | Track | LR | Params | Final Val EMA | R8 Val EMA | Tail10 Min/Mean | Frozen `tau` | Tier-1 Energy Mean/Max (J) | Source |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        for track, alpha in (("track_a", None), ("track_b", 0.1)):
            key = _stratum_key(track, alpha, ds)
            a = anchors.get(key)
            t_lbl = "Track A" if alpha is None else "Track B (0.1)"
            if a is None:
                lines.append(f"| `{ds}` | {t_lbl} | - | - | MISSING | - | - | - | - | - |")
                continue
            em = "-" if a.get("tier1_energy_mean_j") is None else f"{a['tier1_energy_mean_j']:.3f}"
            ex = "-" if a.get("tier1_energy_max_j") is None else f"{a['tier1_energy_max_j']:.3f}"
            lr_val = a.get("lr", cfg["federated"]["dataset_lr"][ds])
            lines.append(
                f"| `{ds}` | {t_lbl} | {lr_val} | {a['params']} | {a['final_val_ema']:.4f} | "
                f"{a['round8_val_ema']:.4f} | {a['tail10_min']:.4f} / {a['tail10_mean']:.4f} | "
                f"{a['tau']:.4f} | {em} / {ex} | `{a.get('source', 'fresh')}` |"
            )

    lines.extend(
        [
            "",
            "## 2. Fine `lambda_rd in {24, 28, 32}` vs. `stc_capped_gr_02`, `stc_capped_gr`, and `topk2_capped_gr_05`",
            "",
        ]
    )

    by_stratum: dict[tuple[str, float | None, str], dict[str, Path]] = {}
    for j in jobs:
        by_stratum.setdefault((j.track, j.alpha, j.dataset), {})[j.label] = j.run_dir(root)

    records: list[dict[str, Any]] = []
    ordered = [*BASELINES_FINE, *(f"heterocomp_lam{int(lam)}" for lam in LAMBDA_SWEEP_FINE)]
    for (track, alpha, ds), dirs in by_stratum.items():
        tau_entry = anchors.get(_stratum_key(track, alpha, ds))
        tau = None if tau_entry is None else float(tau_entry["tau"])
        t_lbl = "Track A" if alpha is None else "Track B (0.1)"
        lines.extend(
            [
                f"### `{ds}` | {t_lbl} | `tau={tau}`",
                "",
                "| Method | Final Val EMA | Best Val EMA | `b2t` (KB) | Total KB | Miss % | T1 Energy Mean/Max (J) | vs `stc_02` @ Common Budget | vs `stc_05` @ Common Budget | vs `topk2_05` @ Common Budget | Arm Share |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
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
            arm_str = format_arm_share(summary, rdir)
            comps = []
            for base in BASELINES_FINE:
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
                f"{comps[0]} | {comps[1]} | {comps[2]} | `{arm_str}` |"
            )
            records.append(
                {
                    "track": track,
                    "alpha": alpha,
                    "dataset": ds,
                    "label": lbl,
                    "arm_share": arm_str,
                    **ev,
                }
            )
        lines.append("")

    md_text = "\n".join(lines) + "\n"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(md_text, encoding="utf-8")
    payload = {"anchors": anchors, "runs": records}
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[precheck-report] Wrote {output_md} and {output_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1B pre-Pilot-v6 validation precheck")
    parser.add_argument("--config", default="configs/pilot_v6.yaml")
    parser.add_argument("--stage", choices=("anchors", "run", "report"), required=True)
    parser.add_argument("--mode", choices=("fine",), default="fine")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--recompute-all-anchors", action="store_true")
    parser.add_argument("--output-report", default="precheck_report.md")
    parser.add_argument("--output-json", default="precheck_report.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage == "anchors":
        run_precheck_anchors(
            cfg,
            download_public=args.download_public,
            recompute_all=args.recompute_all_anchors,
        )
    elif args.stage == "run":
        run_precheck_jobs(
            cfg,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            download_public=args.download_public,
            mode=args.mode,
        )
    else:
        generate_precheck_report(
            cfg,
            output_md=Path(args.output_report),
            output_json=Path(args.output_json),
            mode=args.mode,
        )


if __name__ == "__main__":
    main()
