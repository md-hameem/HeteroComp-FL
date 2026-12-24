"""Protocol v7 P2 report evaluator: Minimax Regret, Censoring, Waste, and Paired CIs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.eval.metrics import evaluate_target_censoring  # noqa: E402
from run_p2_evidence import P2Job, build_p2_jobs, validate_p2_config  # noqa: E402

P2_REPORT_SCHEMA = "p2_evidence_report_v1"
STATIC_BASELINE_METHODS: tuple[str, ...] = (
    "dense_sign_ef",
    "stc_capped_gr",
    "stc_capped_gr_02",
    "topk2_capped_gr_05",
    "stc_best_val",
)


def paired_bootstrap_ci(
    diffs: list[float] | np.ndarray,
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 13,
) -> dict[str, float]:
    """Non-parametric paired bootstrap 95% CI (for n >= 5; preferred over Wilcoxon on n = 5)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        val = float(arr.mean())
        return {"n": int(arr.size), "mean": val, "ci_low": val, "ci_high": val}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "ci_low": lo,
        "ci_high": hi,
    }


def paired_t_ci(diffs: list[float] | np.ndarray, *, alpha: float = 0.05) -> dict[str, float]:
    """Two-sided Student paired t-interval and p-value (explicitly avoids Wilcoxon on n = 5)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": mean, "se": 0.0, "ci_low": mean, "ci_high": mean, "p_value": 1.0}
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n)
    if se <= 1e-15:
        return {
            "n": n,
            "mean": mean,
            "se": 0.0,
            "ci_low": mean,
            "ci_high": mean,
            "p_value": 0.0 if abs(mean) > 1e-12 else 1.0,
        }
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    t_stat, p_val = stats.ttest_1samp(arr, 0.0)
    return {
        "n": n,
        "mean": mean,
        "se": se,
        "ci_low": mean - t_crit * se,
        "ci_high": mean + t_crit * se,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def score_at_byte_budget(
    round_rows: list[dict[str, Any]],
    byte_budget: int,
    *,
    score_key: str = "ema_score",
) -> float:
    """Return latest ``score_key`` reached within cumulative uplink ``byte_budget``."""
    best = 0.0
    for row in round_rows:
        if int(row.get("sim_cum_bytes", 0)) <= byte_budget:
            best = float(row.get(score_key, row.get("val_score", 0.0)))
        else:
            break
    return best


def compute_minimax_regret(
    method_scores: dict[str, float],
    static_methods: tuple[str, ...] = STATIC_BASELINE_METHODS,
) -> dict[str, float | None]:
    """Compute ``regret(m) = max_{s in static} acc(s) - acc(m)`` for one cell.

    Returns ``None`` for every method when the block has no static reference
    comparators (e.g. ``ablations``, ``int8_dl``, ``audit_controls``), instead of
    emitting a misleading ``+0.0000`` regret.
    """
    present_static = [m for m in static_methods if m in method_scores]
    if not present_static:
        return {m: None for m in method_scores}
    oracle_static = max(float(method_scores[m]) for m in present_static)
    return {m: oracle_static - float(score) for m, score in method_scores.items()}


def _load_round_rows(run_dir: Path) -> list[dict[str, Any]]:
    rm = run_dir / "round_metrics.jsonl"
    if not rm.is_file():
        return []
    return [json.loads(ln) for ln in rm.read_text(encoding="utf-8").splitlines() if ln]


def _censor_stats(
    runs: list[dict[str, Any]],
    round_rows_list: list[list[dict[str, Any]]],
    *,
    tau: float | None,
    consecutive: int = 2,
) -> dict[str, Any]:
    n_total = len(runs)
    if n_total == 0:
        return {
            "n": 0,
            "reached": 0,
            "reached_fraction": 0.0,
            "median_stop_kb": None,
            "b2t_median_kb": None,
            "b2t_iqr_kb": None,
            "censored_lb_kb": None,
            "b2t_status": "empty",
        }
    reached_bytes: list[int] = []
    all_total_bytes: list[int] = []
    for summary, rrows in zip(runs, round_rows_list, strict=True):
        all_total_bytes.append(int(summary["total_sim_bytes"]))
        if tau is not None and rrows:
            emas = [float(r["ema_score"]) for r in rrows]
            byt = [int(r["sim_cum_bytes"]) for r in rrows]
            cinfo = evaluate_target_censoring(emas, byt, target_score=tau, consecutive_required=consecutive)
            if cinfo["reached_target"] and cinfo["bytes_to_target"] is not None:
                reached_bytes.append(int(cinfo["bytes_to_target"]))
        elif summary.get("reached_target") and summary.get("bytes_to_target") is not None:
            reached_bytes.append(int(summary["bytes_to_target"]))

    reached_cnt = len(reached_bytes)
    stop_kb = np.asarray(all_total_bytes, dtype=np.float64) / 1024.0
    median_stop_kb = float(np.median(stop_kb)) if stop_kb.size else None
    all_reached = reached_cnt == n_total and reached_cnt > 0
    if all_reached:
        arr_kb = np.asarray(reached_bytes, dtype=np.float64) / 1024.0
        q25, q50, q75 = np.percentile(arr_kb, [25.0, 50.0, 75.0])
        b2t_med: float | None = float(q50)
        b2t_iqr: float | None = float(q75 - q25)
        censored_lb_kb: float | None = None
        b2t_status = "all_reached"
    else:
        # Any right-censoring leaves the unconditional median B2T unobserved: report
        # a lower bound from median stopping bytes instead of the conditional
        # reacher-only median/min-endpoint artifact.
        b2t_med = None
        b2t_iqr = None
        censored_lb_kb = median_stop_kb
        b2t_status = "not_reached"
    return {
        "n": n_total,
        "reached": reached_cnt,
        "reached_fraction": reached_cnt / n_total,
        "median_stop_kb": median_stop_kb,
        "b2t_median_kb": b2t_med,
        "b2t_iqr_kb": b2t_iqr,
        "censored_lb_kb": censored_lb_kb,
        "b2t_status": b2t_status,
    }


def build_p2_report(
    cfg: dict[str, Any],
    *,
    block: str = "main",
    anchors_path: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate completed runs for ``block`` into tables, Minimax Regret, and paired CIs."""
    validate_p2_config(cfg)
    run_root = Path(cfg["paths"]["run_root"])
    if anchors_path is not None:
        a_file = Path(anchors_path)
    else:
        run_anchors = run_root / "p2_val_anchors.json"
        repo_anchors = ROOT_DIR / "experiments" / "p2_val_anchors.json"
        a_file = run_anchors if run_anchors.is_file() else repo_anchors
    anchors: dict[str, Any] = {}
    if a_file.is_file():
        anchors = json.loads(a_file.read_text(encoding="utf-8")).get("anchors", {})

    jobs = build_p2_jobs(cfg, block)
    records: list[tuple[P2Job, dict[str, Any], list[dict[str, Any]]]] = []
    missing_runs: list[str] = []
    for job in jobs:
        rdir = job.run_dir(run_root)
        sfile = rdir / "summary.json"
        if not sfile.is_file():
            missing_runs.append(str(rdir))
            continue
        summary = json.loads(sfile.read_text(encoding="utf-8"))
        records.append((job, summary, _load_round_rows(rdir)))

    # Group by (radio_speed, track, alpha, dataset, variant_name)
    by_stratum_method: dict[tuple[str, str, float | None, str, str], list[tuple[P2Job, dict[str, Any], list[dict[str, Any]]]]] = {}
    by_cell: dict[tuple[str, str, float | None, str, int], dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
    for job, summary, rrows in records:
        by_stratum_method.setdefault(
            (job.radio_speed, job.track, job.alpha, job.dataset, job.variant_name), []
        ).append((job, summary, rrows))
        by_cell.setdefault(
            (job.radio_speed, job.track, job.alpha, job.dataset, job.seed), {}
        )[job.variant_name] = (summary, rrows)

    # Common-budget matched EMA and Minimax Regret per cell.
    regret_by_method: dict[str, list[float | None]] = {}
    matched_scores_by_stratum_method: dict[tuple[str, str, float | None, str, str], list[float]] = {}
    regret_by_stratum_method: dict[tuple[str, str, float | None, str, str], list[float | None]] = {}
    fixed_budget_attainment: dict[tuple[str, str, float | None, str, str], list[float]] = {}
    test_diff_vs_stc_best: dict[str, list[float]] = {}

    for cell_key, m_map in sorted(by_cell.items()):
        r_spd, trk, alpha, ds, _seed = cell_key
        if not m_map:
            continue
        common_b = min(int(s["total_sim_bytes"]) for s, _ in m_map.values())
        cell_scores = {
            m: score_at_byte_budget(rrows, common_b, score_key="ema_score")
            for m, (_s, rrows) in m_map.items()
        }
        cell_regret = compute_minimax_regret(cell_scores)
        a_tag_cell = "natural" if alpha is None else f"{float(alpha):g}"
        tau_cell = (anchors.get(f"{trk}|alpha={a_tag_cell}|{ds}") or {}).get("mean_tau")
        for m, sc in cell_scores.items():
            matched_scores_by_stratum_method.setdefault((r_spd, trk, alpha, ds, m), []).append(sc)
            regret_by_stratum_method.setdefault((r_spd, trk, alpha, ds, m), []).append(cell_regret[m])
            regret_by_method.setdefault(m, []).append(cell_regret[m])
            if tau_cell is not None:
                fixed_budget_attainment.setdefault((r_spd, trk, alpha, ds, m), []).append(
                    1.0 if sc >= float(tau_cell) else 0.0
                )

        if "heterocomp" in m_map and "stc_best_val" in m_map:
            s_hc = m_map["heterocomp"][0].get("final_test_score")
            s_sbv = m_map["stc_best_val"][0].get("final_test_score")
            if s_hc is not None and s_sbv is not None:
                diff = float(s_hc) - float(s_sbv)
                test_diff_vs_stc_best.setdefault(f"{r_spd}|{trk}|{ds}", []).append(diff)
                test_diff_vs_stc_best.setdefault("POOLED_ALL", []).append(diff)

    table_rows: list[dict[str, Any]] = []
    for key, items in sorted(by_stratum_method.items()):
        r_spd, trk, alpha, ds, variant = key
        a_tag = "natural" if alpha is None else f"{float(alpha):g}"
        a_key = f"{trk}|alpha={a_tag}|{ds}"
        tau_val = (anchors.get(a_key) or {}).get("mean_tau")
        runs = [s for _, s, _ in items]
        rrows_l = [r for _, _, r in items]
        censor = _censor_stats(runs, rrows_l, tau=None if tau_val is None else float(tau_val))
        test_vals = [float(s["final_test_score"]) for s in runs if s.get("final_test_score") is not None]
        val_vals = [float(s["final_val_score"]) for s in runs]
        kb_vals = [float(s["total_sim_bytes"]) / 1024.0 for s in runs]
        up_dn_kb = [float(s.get("total_sim_up_plus_down_bytes", s["total_sim_bytes"])) / 1024.0 for s in runs]
        abst_vals = [float(s.get("abstained_pct", 0.0)) for s in runs]
        lost_vals = [float(s.get("lost_pct", 0.0)) for s in runs]
        waste_kb = [float(s.get("on_air_cutoff_wasted_bytes", 0)) / 1024.0 for s in runs]
        eng_vals = [float(s.get("mean_sim_energy_j", 0.0)) for s in runs]
        m_scores = matched_scores_by_stratum_method.get(key, [])
        r_vals = regret_by_stratum_method.get(key, [])
        valid_r = [float(v) for v in r_vals if v is not None]
        attain_vals = fixed_budget_attainment.get(key, [])
        table_rows.append(
            {
                "radio_speed": r_spd,
                "track": trk,
                "alpha": alpha,
                "dataset": ds,
                "variant": variant,
                "n_completed": len(runs),
                "tau": tau_val,
                "reached": f"{censor['reached']}/{censor['n']}",
                "reached_count": int(censor["reached"]),
                "reached_fraction": float(censor["reached_fraction"]),
                "median_stop_kb": censor["median_stop_kb"],
                "b2t_status": censor["b2t_status"],
                "b2t_median_kb": censor["b2t_median_kb"],
                "b2t_iqr_kb": censor["b2t_iqr_kb"],
                "censored_lb_kb": censor["censored_lb_kb"],
                "test_mean": float(statistics.mean(test_vals)) if test_vals else None,
                "test_std": float(statistics.stdev(test_vals)) if len(test_vals) > 1 else 0.0,
                "val_ema_mean": float(statistics.mean(val_vals)),
                "matched_val_ema_mean": float(statistics.mean(m_scores)) if m_scores else None,
                "mean_regret": float(statistics.mean(valid_r)) if valid_r else None,
                "max_regret": float(max(valid_r)) if valid_r else None,
                "fixed_budget_attainment": float(statistics.mean(attain_vals)) if attain_vals else None,
                "fixed_budget_attainment_n": len(attain_vals),
                "total_kb_mean": float(statistics.mean(kb_vals)),
                "up_plus_down_kb_mean": float(statistics.mean(up_dn_kb)),
                "abstained_pct": float(statistics.mean(abst_vals)),
                "lost_pct": float(statistics.mean(lost_vals)),
                "wasted_kb_mean": float(statistics.mean(waste_kb)),
                "energy_j_mean": float(statistics.mean(eng_vals)),
            }
        )

    minimax_summary: dict[str, dict[str, Any]] = {}
    for m, vals in sorted(regret_by_method.items()):
        valid = [float(v) for v in vals if v is not None]
        minimax_summary[m] = {
            "mean_regret": float(statistics.mean(valid)) if valid else None,
            "max_regret": float(max(valid)) if valid else None,
            "n_cells": len(vals),
        }
    ci_summary = {
        k: {
            "bootstrap_95": paired_bootstrap_ci(diffs),
            "paired_t_95": paired_t_ci(diffs),
        }
        for k, diffs in sorted(test_diff_vs_stc_best.items())
    }

    return {
        "schema_version": P2_REPORT_SCHEMA,
        "block": block,
        "completed_runs": len(records),
        "expected_runs": len(jobs),
        "missing_runs_count": len(missing_runs),
        "b2t_reporting_note": (
            "Whenever reached < N the unconditional median bytes-to-target is unobserved; "
            "rows report 'Not reached (>median_stop_kb KB) [r/N]' instead of a conditional "
            "reacher-only median."
        ),
        "minimax_regret_note": (
            "mean_regret/max_regret are null (N/A) when no static reference comparators are present."
        ),
        "fixed_budget_attainment_definition": (
            "Fraction of cells reaching the Validation anchor target tau at the per-cell "
            "matched common cumulative uplink budget."
        ),
        "minimax_regret_summary": minimax_summary,
        "paired_cis_heterocomp_minus_stc_best_val": ci_summary,
        "rows": table_rows,
    }


def render_p2_markdown(report: dict[str, Any]) -> str:
    """Render clean Markdown tables for Protocol v7 P2 results."""
    lines = [
        f"# Protocol v7 P2 Evidence Report (`block={report['block']}`)",
        "",
        f"- Completed Runs: **{report['completed_runs']} / {report['expected_runs']}**",
        "",
        "## 1. Per-Stratum Summary (Test, Matched-Byte Val, Right-Censored B2T, Waste)",
        "",
        "| Radio | Track | Dataset | Method | N | Reached | B2T Med [IQR] (KB) | Fixed-Budget Attain | Test Score | Matched Val | Mean Regret | Total KB | Abstain % | Lost % | Wasted KB | Energy (J) |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["rows"]:
        t_str = f"{r['test_mean']:.4f}" if r["test_mean"] is not None else "-"
        m_str = f"{r['matched_val_ema_mean']:.4f}" if r["matched_val_ema_mean"] is not None else "-"
        reg_str = f"{r['mean_regret']:+.4f}" if r["mean_regret"] is not None else "N/A"
        attain = r.get("fixed_budget_attainment")
        attain_str = f"{attain * 100:.1f}%" if attain is not None else "N/A"
        if r.get("b2t_status") == "all_reached" and r["b2t_median_kb"] is not None:
            b2t_str = f"{r['b2t_median_kb']:.1f} [{r['b2t_iqr_kb']:.1f}]"
        elif r.get("b2t_status") == "not_reached" and r.get("median_stop_kb") is not None:
            b2t_str = f"Not reached (>{r['median_stop_kb']:.1f} KB) [{r['reached']}]"
        elif r["censored_lb_kb"] is not None:
            b2t_str = f"Not reached (>{r['censored_lb_kb']:.1f} KB) [{r['reached']}]"
        else:
            b2t_str = "-"
        lines.append(
            f"| {r['radio_speed']} | {r['track']} | {r['dataset']} | {r['variant']} | "
            f"{r['n_completed']} | {r['reached']} | {b2t_str} | {attain_str} | {t_str} | {m_str} | {reg_str} | "
            f"{r['total_kb_mean']:.1f} | {r['abstained_pct']:.2f}% | {r['lost_pct']:.2f}% | "
            f"{r['wasted_kb_mean']:.1f} | {r['energy_j_mean']:.3f} |"
        )

    lines.extend(["", "## 2. Minimax Regret Summary (`regret = max_static - method` at Common Bytes)", ""])
    if report.get("minimax_regret_note"):
        lines.extend([f"_Note:_ {report['minimax_regret_note']}", ""])
    lines.append("| Method | Cells | Mean Regret | Max (Worst-Case) Regret |")
    lines.append("|---|---:|---:|---:|")
    for m, stats_m in report["minimax_regret_summary"].items():
        mean_s = f"{stats_m['mean_regret']:+.4f}" if stats_m["mean_regret"] is not None else "N/A"
        max_s = f"{stats_m['max_regret']:+.4f}" if stats_m["max_regret"] is not None else "N/A"
        lines.append(f"| {m} | {stats_m['n_cells']} | {mean_s} | {max_s} |")

    if report["paired_cis_heterocomp_minus_stc_best_val"]:
        lines.extend(
            [
                "",
                "## 3. Paired 95% CIs (`heterocomp - stc_best_val` Final Test, Bootstrap 10k + Paired t)",
                "",
                "| Slice | n | Mean Diff | Bootstrap 95% CI | Paired t 95% CI | p-value |",
                "|---|---:|---:|---|---|---:|",
            ]
        )
        for k, ci in report["paired_cis_heterocomp_minus_stc_best_val"].items():
            b = ci["bootstrap_95"]
            t = ci["paired_t_95"]
            lines.append(
                f"| {k} | {b['n']} | {b['mean']:+.4f} | [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] | "
                f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['p_value']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Protocol v7 P2 evidence runs")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "p2_evidence.yaml"))
    parser.add_argument("--block", default="main")
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--anchors-path", default=None)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-json", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.run_root:
        cfg["paths"]["run_root"] = str(args.run_root)
    report = build_p2_report(cfg, block=args.block, anchors_path=args.anchors_path)
    md = render_p2_markdown(report)
    run_root = Path(cfg["paths"]["run_root"])
    out_md = Path(args.out_md) if args.out_md else run_root / f"p2_{args.block}_report.md"
    out_json = Path(args.out_json) if args.out_json else run_root / f"p2_{args.block}_report.json"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
