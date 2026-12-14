"""Pre-Step-D3 Edge-IIoTset leak audit & Validation-only Golomb-Rice bake-off (Spec v3.2)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (SRC_DIR,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import (  # noqa: E402
    DatasetBundle,
    audit_edge_iiot_serialization_leak,
    load_dataset_bundle,
    resolve_dataset_dir,
)
from heterocomp.eval.metrics import evaluate_target_censoring  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.runtime.kaggle import TimeBudgetGuard, is_run_complete, shard_jobs  # noqa: E402

BAKEOFF_DATASETS = ("uci_har", "wisdm", "edge_iiot")
BAKEOFF_TRACKS = (
    ("track_a", None),
    ("track_b", 0.1),
)
CSI_CHECK_METHODS = (
    "topk4_capped_gr",
    "topk2_capped_gr",
    "anycost_rate_map",
    "unified_rd_lam2",
    "unified_rd_lam5",
)


@dataclass(frozen=True)
class BakeoffSpec:
    """Single bake-off experiment specification."""

    label: str
    method: str
    lambda_rd: float = 2.0
    rate_est_error_frac: float = 0.0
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


def _method_specs() -> list[tuple[str, str, float]]:
    return [
        ("fedavg_ref", "fedavg_ref", 0.0),
        ("dense_sign_ef", "dense_sign_ef", 0.0),
        ("dense_2bit_ef", "dense_2bit_ef", 0.0),
        ("sparse_02_8b_ef", "sparse_02_8b_ef", 0.0),
        ("stc_golomb_ef", "stc_golomb_ef", 0.0),
        ("topk4_capped_gr", "topk4_capped_gr", 0.0),
        ("topk2_capped_gr", "topk2_capped_gr", 0.0),
        ("anycost_rate_map", "anycost_rate_map", 0.0),
        ("unified_rd_lam2", "unified_rd_controller", 2.0),
        ("unified_rd_lam5", "unified_rd_controller", 5.0),
    ]


def build_bakeoff_jobs(seed: int = 13, radio_speed: str = "100kbps_tight") -> list[BakeoffSpec]:
    jobs: list[BakeoffSpec] = []
    for track, alpha in BAKEOFF_TRACKS:
        for ds in BAKEOFF_DATASETS:
            for label, method, lam in _method_specs():
                jobs.append(
                    BakeoffSpec(
                        label=label,
                        method=method,
                        lambda_rd=lam,
                        rate_est_error_frac=0.0,
                        track=track,
                        alpha=alpha,
                        dataset=ds,
                        seed=seed,
                        radio_speed=radio_speed,
                        subdir="main",
                    )
                )
    return jobs


def build_csi_noise_jobs(seed: int = 13, radio_speed: str = "100kbps_tight") -> list[BakeoffSpec]:
    spec_by_label = {label: (method, lam) for label, method, lam in _method_specs()}
    jobs: list[BakeoffSpec] = []
    for label in CSI_CHECK_METHODS:
        method, lam = spec_by_label[label]
        jobs.append(
            BakeoffSpec(
                label=f"{label}_csi15",
                method=method,
                lambda_rd=lam,
                rate_est_error_frac=0.15,
                track="track_a",
                alpha=None,
                dataset="uci_har",
                seed=seed,
                radio_speed=radio_speed,
                subdir="csi_noise_15pct",
            )
        )
    return jobs


def _locate_edge_iiot_csv(data_root: str | Path) -> Path:
    ds_dir = resolve_dataset_dir(data_root, "edge_iiot")
    csv_candidates = sorted(ds_dir.rglob("*.csv")) if ds_dir.exists() else []
    if not csv_candidates:
        raise FileNotFoundError(f"No Edge-IIoTset CSV found under {ds_dir}")
    preferred = [p for p in csv_candidates if "DNN-EdgeIIoT" in p.name] or [
        p for p in csv_candidates if "ML-EdgeIIoT" in p.name or "DNN" in p.name or "ML" in p.name
    ]
    return preferred[0] if preferred else csv_candidates[0]


def run_leak_audit(
    cfg: dict[str, Any],
    seed: int = 13,
    strict: bool = True,
) -> dict[str, Any]:
    """Run BEFORE/AFTER serialization leak, dedup, and 1-col stump/NB audit on Edge-IIoTset."""
    ds_cfg = cfg["datasets"]["edge_iiot"]
    csv_path = _locate_edge_iiot_csv(cfg["paths"]["data_root"])
    df_raw = pd.read_csv(csv_path, low_memory=False)
    report = audit_edge_iiot_serialization_leak(
        df_raw=df_raw,
        seed=seed,
        num_features=int(ds_cfg["num_features"]),
        session_block_size=int(ds_cfg["session_block_size"]),
    )
    report["csv_path"] = str(csv_path)

    out_path = Path(cfg["paths"]["run_root"]) / "edge_leak_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[Edge-IIoTset Leak Audit] rows={report['rows_total']} -> dedup={report['rows_after_dedup']} "
        f"(removed={report['dedup_removed']}), cross_split_dups={report['cross_split_exact_duplicates_after']}, "
        f"mixed_cols_before={report['mixed_absence_cols_before_count']}, "
        f"mixed_cols_after={report['mixed_absence_cols_after_count']}, "
        f"gnb46_before={report['canary_gnb_46f_before']:.4f}, gnb46_after={report['canary_gnb_46f_after']:.4f}, "
        f"max_1col_after={report['max_single_col_acc_after']:.4f}, "
        f"passed={report['leak_free_passed']}",
        flush=True,
    )
    if strict and not report["leak_free_passed"]:
        raise AssertionError(
            f"Edge-IIoTset leak check FAILED: mixed_after={report['mixed_absence_cols_after_count']}, "
            f"cross_dups={report['cross_split_exact_duplicates_after']}, "
            f"max_1col_after={report['max_single_col_acc_after']:.4f}"
        )
    return report


def _execute_jobs(
    cfg: dict[str, Any],
    jobs: list[BakeoffSpec],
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
    print(f"[Bakeoff] Shard {shard_index}/{num_shards}: {len(sharded)}/{len(jobs)} jobs", flush=True)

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
            print(f"[Bakeoff] Budget guard stopping with {guard.remaining_seconds() / 60:.1f}m left")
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
                    print(f"[Bakeoff] Skipping missing dataset {spec.dataset}: {exc}")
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


def _fmt_arms(s: dict[str, Any]) -> str:
    return (
        f"{s.get('arm_dense_1b_pct', 0.0):.1f}/"
        f"{s.get('arm_dense_2b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_2b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_4b_pct', 0.0):.1f}/"
        f"{s.get('arm_sp_8b_pct', 0.0):.1f}/"
        f"{s.get('arm_stc_1b_pct', 0.0):.1f}/"
        f"{s.get('no_update_pct', 0.0):.1f}"
    )


def _compute_tau_from_ref(ref_dir: Path, dataset: str, ref_window: int = 10) -> tuple[float, float] | None:
    r_path = ref_dir / "round_metrics.jsonl"
    if not r_path.is_file():
        return None
    lines = [json.loads(ln) for ln in r_path.read_text(encoding="utf-8").splitlines() if ln]
    if not lines:
        return None
    tail = lines[-min(ref_window, len(lines)) :]
    a_ref = sum(float(ln["val_score"]) for ln in tail) / len(tail)
    if dataset == "edge_iiot":
        tau = max(0.0, round(a_ref - 0.02, 4))
    else:
        tau = max(0.0, math.floor((a_ref - 0.01) * 1000.0) / 1000.0)
    return float(a_ref), float(tau)


def _eval_run_against_tau(run_dir: Path, tau: float | None) -> dict[str, Any] | None:
    s_path = run_dir / "summary.json"
    r_path = run_dir / "round_metrics.jsonl"
    if not s_path.is_file() or not r_path.is_file():
        return None
    s = json.loads(s_path.read_text(encoding="utf-8"))
    lines = [json.loads(ln) for ln in r_path.read_text(encoding="utf-8").splitlines() if ln]
    if tau is not None:
        censor = evaluate_target_censoring(
            [float(ln["ema_score"]) for ln in lines],
            [int(ln["sim_cum_bytes"]) for ln in lines],
            target_score=tau,
            consecutive_required=2,
        )
    else:
        censor = {"reached_target": False, "bytes_to_target": None, "rounds_to_target": None}
    total_kb = float(s["total_sim_bytes"]) / 1024.0
    if censor["reached_target"] and censor["bytes_to_target"] is not None:
        b2t_str = f"{float(censor['bytes_to_target']) / 1024.0:.1f}"
        r2t_str = f"{int(censor['rounds_to_target'])}"
    else:
        b2t_str = f">{total_kb:.1f} (NR)"
        r2t_str = "NR"
    min_d = s.get("min_realized_delta")
    min_d_str = "—" if min_d is None else f"{float(min_d):.4f}"
    return {
        "summary": s,
        "reached": bool(censor["reached_target"]),
        "b2t_str": b2t_str,
        "r2t_str": r2t_str,
        "total_kb": total_kb,
        "val_ema": float(s["final_val_score"]),
        "miss_pct": float(s["deadline_miss_rate"]) * 100.0,
        "eng_bind_pct": float(s.get("energy_binding_pct", 0.0)),
        "eng_drop_pct": float(s.get("energy_drop_pct", 0.0)),
        "min_delta_str": min_d_str,
        "arms_str": _fmt_arms(s),
    }


def generate_bakeoff_report(
    cfg: dict[str, Any],
    seed: int = 13,
    radio_speed: str = "100kbps_tight",
    report_path: str | Path = "/kaggle/working/bakeoff_v1_report.md",
) -> str:
    """Compile Part 1 leak audit + Part 2 validation bake-off tables (zero Test data)."""
    run_root = Path(cfg["paths"]["run_root"])
    lines: list[str] = [
        "# HeteroComp-FL Pre-Step-D3 Serialization Leak Audit & Validation Bake-Off (`seed=13`, Validation Split ONLY)",
        "",
        "> **Strict Protocol:** No Test-split metrics were evaluated or used anywhere in this report.",
        "",
    ]

    # Part 1: Edge-IIoTset Leak Audit
    audit_path = run_root / "edge_leak_audit.json"
    lines.append("## Part 1 — Edge-IIoTset Serialization Leak Audit (`F5`, arXiv:2608.15761)")
    lines.append("")
    if audit_path.is_file():
        aud = json.loads(audit_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                f"- **CSV:** `{aud.get('csv_path', 'unknown')}`",
                f"- **Rows:** `{aud['rows_total']}` raw -> `{aud['rows_after_dedup']}` after exact-row dedup (`{aud['dedup_removed']}` duplicates removed)",
                f"- **Cross-Split Exact Duplicate Rows (Train/Val/Test):** `{aud['cross_split_exact_duplicates_after']}`",
                f"- **Mixed Absence-Encoding Columns:** `{aud['mixed_absence_cols_before_count']}` (BEFORE) -> `{aud['mixed_absence_cols_after_count']}` (AFTER)",
                f"- **Val Majority-Class Baseline (`Normal` vs `Attack`):** `{aud['majority_baseline_val_before']:.4f}` (BEFORE) / `{aud['majority_baseline_val_after']:.4f}` (AFTER)",
                f"- **46-Feature Gaussian NB Canary (`Normal` vs `Attack` Held-Out Val):** `{aud['canary_gnb_46f_before']:.4f}` (BEFORE) -> `{aud['canary_gnb_46f_after']:.4f}` (AFTER)",
                f"- **Max Single-Column Accuracy (AFTER):** `{aud['max_single_col_acc_after']:.4f}` | **Hard Leak-Free Verdict:** `{'PASS' if aud['leak_free_passed'] else 'FAIL'}`",
                "",
                "### Top-5 Single-Column Held-Out Accuracies (`Normal` vs `Attack`, BEFORE vs AFTER)",
                "",
                "| Rank | Column (BEFORE Top-5) | Raw Spellings Before | Stump Before | NB Before | Column (AFTER Top-5) | Stump After | NB After |",
                "| ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: |",
            ]
        )
        t5b = aud.get("top5_before", [])
        t5a = aud.get("top5_after", [])
        for idx in range(max(len(t5b), len(t5a))):
            rb = t5b[idx] if idx < len(t5b) else {}
            ra = t5a[idx] if idx < len(t5a) else {}
            sp_b = ", ".join(rb.get("absence_spellings_before", [])) or "—"
            lines.append(
                f"| {idx + 1} | `{rb.get('column', '—')}` | `{sp_b}` | "
                f"{rb.get('stump_acc_before', 0.0):.4f} | {rb.get('nb_acc_before', 0.0):.4f} | "
                f"`{ra.get('column', '—')}` | {ra.get('stump_acc_after', 0.0):.4f} | {ra.get('nb_acc_after', 0.0):.4f} |"
            )
        lines.extend(
            [
                "",
                "### All 46 Retained Columns — Absence Token Purity & Held-Out Stump/NB Audit",
                "",
                "| # | Column | Raw Absence Spellings (Before) | Purity (Before) | Stump Before | NB Before | Stump After | NB After | Mixed After |",
                "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for c_i, col_rec in enumerate(aud.get("per_column", []), start=1):
            sp = ", ".join(col_rec.get("absence_spellings_before", [])) or "none"
            pur = col_rec.get("absence_purity_before")
            pur_s = "—" if pur is None or (isinstance(pur, float) and math.isnan(pur)) else f"{pur:.4f}"
            lines.append(
                f"| {c_i} | `{col_rec['column']}` | `{sp}` | {pur_s} | "
                f"{col_rec['stump_acc_before']:.4f} | {col_rec['nb_acc_before']:.4f} | "
                f"{col_rec['stump_acc_after']:.4f} | {col_rec['nb_acc_after']:.4f} | {col_rec['mixed_absence_after']} |"
            )
        lines.append("")
    else:
        lines.extend(["*(No `edge_leak_audit.json` found under run_root.)*", ""])

    # Part 2A & 2B: Validation Target Anchors + Track A / Track B Bake-Off Tables
    taus: dict[tuple[str, float | None, str], float] = {}
    lines.append("## Part 2A — Zero-Miss `fedavg_ref` Validation Targets ($\\tau_{d,\\alpha}$)")
    lines.append("")
    lines.append("| Track | Alpha | Dataset | `fedavg_ref` Final 10r Mean | Frozen Validation $\\tau_{d,\\alpha}$ | Final Val EMA | Uncompressed Total KB |")
    lines.append("| :--- | :---: | :--- | ---: | ---: | ---: | ---: |")
    for track, alpha in BAKEOFF_TRACKS:
        for ds in BAKEOFF_DATASETS:
            ref_spec = BakeoffSpec(
                label="fedavg_ref",
                method="fedavg_ref",
                lambda_rd=0.0,
                track=track,
                alpha=alpha,
                dataset=ds,
                seed=seed,
                radio_speed=radio_speed,
                subdir="main",
            )
            ref_dir = ref_spec.run_dir(run_root)
            t_info = _compute_tau_from_ref(ref_dir, ds)
            if t_info is None:
                continue
            a_ref, tau = t_info
            taus[(track, alpha, ds)] = tau
            s_ref = json.loads((ref_dir / "summary.json").read_text(encoding="utf-8"))
            lines.append(
                f"| `{track}` | `{alpha if alpha is not None else 'natural'}` | `{ds}` | "
                f"{a_ref:.4f} | **{tau:.4f}** | {float(s_ref['final_val_score']):.4f} | "
                f"{float(s_ref['total_sim_bytes']) / 1024.0:.1f} |"
            )
    lines.append("")

    lines.append(f"## Part 2B — Validation-Only 8-Compressor Bake-Off (`{radio_speed}`, `120` rounds, `seed={seed}`)")
    lines.append("")
    lines.append("Arm breakdown format: `dense_1b / dense_2b / sp_2b / sp_4b / sp_8b / stc_1b / no_update` (% of client-rounds).")
    lines.append("")
    comp_specs = [sp for sp in _method_specs() if sp[0] != "fedavg_ref"]
    for track, alpha in BAKEOFF_TRACKS:
        alpha_tag = f"alpha={alpha}" if alpha is not None else "natural"
        lines.append(f"### `{track}` (`{alpha_tag}`)")
        lines.append("")
        lines.append(
            "| Dataset ($\\tau_{\\text{val}}$) | Method | Reached | `bytes_to_target` (KB) | `rounds_to_target` | Total KB | Val EMA | Miss % | Energy-Bind % (Drop %) | `min_realized_delta` | Arms (`d1b/d2b/sp2/sp4/sp8/stc/no`) |"
        )
        lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |")
        for ds in BAKEOFF_DATASETS:
            tau = taus.get((track, alpha, ds))
            tau_s = f"{tau:.3f}" if tau is not None else "N/A"
            for label, method, lam in comp_specs:
                spec = BakeoffSpec(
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
                ev = _eval_run_against_tau(spec.run_dir(run_root), tau)
                if ev is None:
                    continue
                lines.append(
                    f"| `{ds}` (`{tau_s}`) | `{label}` | {'Y' if ev['reached'] else 'N'} | "
                    f"{ev['b2t_str']} | {ev['r2t_str']} | {ev['total_kb']:.1f} | {ev['val_ema']:.4f} | "
                    f"{ev['miss_pct']:.2f} | {ev['eng_bind_pct']:.1f}% ({ev['eng_drop_pct']:.2f}%) | "
                    f"{ev['min_delta_str']} | `{ev['arms_str']}` |"
                )
        lines.append("")

    # Part 2C: Rate Estimation Error (F11)
    lines.append(f"## Part 2C — Rate-Estimation Error Audit (`F11`, `UCI-HAR`, `track_a`, `{radio_speed}`, `0%` vs `±15%` CSI Noise)")
    lines.append("")
    lines.append(
        "| Method | CSI Noise | Reached | `bytes_to_target` (KB) | `rounds_to_target` | Total KB | Val EMA | Miss % | Energy-Drop % | `min_realized_delta` | Arms (`d1b/d2b/sp2/sp4/sp8/stc/no`) |"
    )
    lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    tau_uci = taus.get(("track_a", None, "uci_har"))
    spec_by_label = {label: (method, lam) for label, method, lam in _method_specs()}
    for label in CSI_CHECK_METHODS:
        method, lam = spec_by_label[label]
        for noise_pct, subdir, r_label in ((0, "main", label), (15, "csi_noise_15pct", f"{label}_csi15")):
            spec = BakeoffSpec(
                label=r_label,
                method=method,
                lambda_rd=lam,
                rate_est_error_frac=noise_pct / 100.0,
                track="track_a",
                alpha=None,
                dataset="uci_har",
                seed=seed,
                radio_speed=radio_speed,
                subdir=subdir,
            )
            ev = _eval_run_against_tau(spec.run_dir(run_root), tau_uci)
            if ev is None:
                continue
            lines.append(
                f"| `{label}` | `±{noise_pct}%` | {'Y' if ev['reached'] else 'N'} | "
                f"{ev['b2t_str']} | {ev['r2t_str']} | {ev['total_kb']:.1f} | {ev['val_ema']:.4f} | "
                f"{ev['miss_pct']:.2f} | {ev['eng_drop_pct']:.2f}% | {ev['min_delta_str']} | `{ev['arms_str']}` |"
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
    print(f"[Report] Saved validation bake-off report to {out_file} ({len(lines)} lines)", flush=True)
    return content


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Edge-IIoT leak audit & Golomb-Rice bake-off.")
    parser.add_argument("--config", default="configs/kaggle.yaml")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["audit", "bakeoff", "csi_check", "report"],
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--radio-speed", default="100kbps_tight")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--report-path", default="/kaggle/working/bakeoff_v1_report.md")
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    parser.add_argument("--allow-leak-fail", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage == "audit":
        run_leak_audit(cfg, seed=args.seed, strict=not args.allow_leak_fail)
    elif args.stage == "bakeoff":
        jobs = build_bakeoff_jobs(seed=args.seed, radio_speed=args.radio_speed)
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
        jobs = build_csi_noise_jobs(seed=args.seed, radio_speed=args.radio_speed)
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
        generate_bakeoff_report(
            cfg,
            seed=args.seed,
            radio_speed=args.radio_speed,
            report_path=args.report_path,
        )


if __name__ == "__main__":
    main()
