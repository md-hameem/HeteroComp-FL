"""Unified deterministic 633-run Master Summary builder for Protocol v7 P2."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_p2_report import (  # noqa: E402
    _load_round_rows,
    compute_minimax_regret,
    paired_bootstrap_ci,
    paired_t_ci,
    score_at_byte_budget,
)
from heterocomp.config import load_config  # noqa: E402
from run_p2_evidence import build_p2_jobs, validate_p2_config  # noqa: E402

MASTER_SUMMARY_SCHEMA = "p2_master_summary_v1"
CROSS_REGIME_BLOCKS: tuple[str, ...] = ("main", "radios", "alpha05", "rc_non_iid")
REGIME_LABELS: dict[tuple[str, str, float | None], str] = {
    ("100kbps_tight", "track_a", None): "Track A (100kbps)",
    ("100kbps_tight", "track_b", 0.5): "alpha=0.5 (100kbps)",
    ("100kbps_tight", "track_b", 0.1): "alpha=0.1 (100kbps)",
    ("100kbps_tight", "rc_non_iid", 0.1): "rc_non_iid (100kbps)",
    ("50kbps_extreme", "track_b", 0.1): "50kbps_extreme (alpha=0.1)",
    ("250kbps_loose", "track_b", 0.1): "250kbps_loose (alpha=0.1)",
}


def _load_block_records(
    cfg: dict[str, Any],
    run_root: Path,
    block: str,
) -> list[tuple[Any, dict[str, Any], list[dict[str, Any]]]]:
    records: list[tuple[Any, dict[str, Any], list[dict[str, Any]]]] = []
    for job in build_p2_jobs(cfg, block):
        rdir = job.run_dir(run_root)
        sfile = rdir / "summary.json"
        if not sfile.is_file():
            raise FileNotFoundError(f"Missing P2 summary for {block}: {sfile}")
        summary = json.loads(sfile.read_text(encoding="utf-8"))
        records.append((job, summary, _load_round_rows(rdir)))
    return records


def _pairwise_table(
    cells: dict[tuple[str, str, float | None, str, int], dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]],
    baselines: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for base in baselines:
        val_diffs: list[float] = []
        test_diffs: list[float] = []
        wins = 0
        test_wins = 0
        for _ck, mp in sorted(cells.items()):
            if "heterocomp" not in mp or base not in mp:
                continue
            s_hc, r_hc = mp["heterocomp"]
            s_b, r_b = mp[base]
            pb = min(int(s_hc["total_sim_bytes"]), int(s_b["total_sim_bytes"]))
            d_val = score_at_byte_budget(r_hc, pb, score_key="ema_score") - score_at_byte_budget(
                r_b, pb, score_key="ema_score"
            )
            val_diffs.append(d_val)
            if d_val > 0.0:
                wins += 1
            t_hc = s_hc.get("final_test_score")
            t_b = s_b.get("final_test_score")
            if t_hc is not None and t_b is not None:
                d_test = float(t_hc) - float(t_b)
                test_diffs.append(d_test)
                if d_test > 0.0:
                    test_wins += 1
        b_ci = paired_bootstrap_ci(val_diffs, n_resamples=10000, seed=13)
        t_ci = paired_t_ci(val_diffs)
        test_t = paired_t_ci(test_diffs)
        rows.append(
            {
                "baseline": base,
                "n_cells": len(val_diffs),
                "matched_val_wins": wins,
                "matched_val_mean_diff": float(t_ci["mean"]),
                "matched_val_boot_ci_low": float(b_ci["ci_low"]),
                "matched_val_boot_ci_high": float(b_ci["ci_high"]),
                "matched_val_p_value": float(t_ci["p_value"]),
                "final_test_wins": test_wins,
                "final_test_mean_diff": float(test_t["mean"]),
                "final_test_p_value": float(test_t["p_value"]),
            }
        )
    return rows


def build_master_summary(cfg: dict[str, Any], run_root: Path) -> dict[str, Any]:
    """Aggregate all 633 Protocol v7 P2 Test runs into a unified structured summary."""
    validate_p2_config(cfg)
    block_records = {blk: _load_block_records(cfg, run_root, blk) for blk in (*CROSS_REGIME_BLOCKS, "ablations", "int8_dl")}

    # 1. Grand 90-cell cross-regime table (570 runs)
    cells_90: dict[tuple[str, str, float | None, str, int], dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
    for blk in CROSS_REGIME_BLOCKS:
        for job, summary, rrows in block_records[blk]:
            ck = (job.radio_speed, job.track, job.alpha, job.dataset, job.seed)
            cells_90.setdefault(ck, {})[job.variant_name] = (summary, rrows)

    pairwise_90 = _pairwise_table(
        cells_90,
        (
            "stc_best_val",
            "topk2_capped_gr_05",
            "stc_capped_gr_02",
            "stc_capped_gr",
            "dense_sign_ef",
            "anycost_rate_map",
            "fedsparq",
        ),
    )

    # Pooled Minimax Regret across the 90 cells (shared methods present in all 90 cells)
    shared_static = ("stc_best_val", "topk2_capped_gr_05", "stc_capped_gr_02")
    regret_pool: dict[str, list[float]] = {m: [] for m in ("heterocomp", *shared_static)}
    for _ck, mp in sorted(cells_90.items()):
        sub_methods = [m for m in ("heterocomp", *shared_static) if m in mp]
        if len(sub_methods) != 4:
            continue
        common_b = min(int(mp[m][0]["total_sim_bytes"]) for m in sub_methods)
        scores = {m: score_at_byte_budget(mp[m][1], common_b, score_key="ema_score") for m in sub_methods}
        reg = compute_minimax_regret(scores, static_methods=shared_static)
        for m in sub_methods:
            regret_pool[m].append(reg[m])

    minimax_90 = {
        m: {
            "n_cells": len(vals),
            "mean_regret": float(statistics.mean(vals)),
            "max_regret": float(max(vals)),
        }
        for m, vals in regret_pool.items()
    }

    # 2. Monotonic online precision escalation table (heterocomp 5-seed mean bit-width mix)
    regime_order = [
        ("100kbps_tight", "track_a", None),
        ("100kbps_tight", "track_b", 0.5),
        ("100kbps_tight", "track_b", 0.1),
        ("100kbps_tight", "rc_non_iid", 0.1),
        ("50kbps_extreme", "track_b", 0.1),
        ("250kbps_loose", "track_b", 0.1),
    ]
    precision_rows: list[dict[str, Any]] = []
    for r_key in regime_order:
        r_spd, trk, alpha = r_key
        hc_runs = [
            mp["heterocomp"][0]
            for (rs, tr, al, _ds, _sd), mp in cells_90.items()
            if (rs, tr, al) == r_key and "heterocomp" in mp
        ]
        if not hc_runs:
            continue
        b1 = statistics.mean(float(s["bit_1_pct"]) for s in hc_runs)
        b2 = statistics.mean(float(s["bit_2_pct"]) for s in hc_runs)
        b4 = statistics.mean(float(s["bit_4_pct"]) for s in hc_runs)
        no_u = statistics.mean(float(s.get("no_update_pct", 0.0)) for s in hc_runs)
        active = max(1e-9, b1 + b2 + b4)
        precision_rows.append(
            {
                "regime": REGIME_LABELS[r_key],
                "radio_speed": r_spd,
                "track": trk,
                "alpha": alpha,
                "n_runs": len(hc_runs),
                "bit_1_pct": float(b1),
                "bit_2_pct": float(b2),
                "bit_4_pct": float(b4),
                "no_update_pct": float(no_u),
                "active_multibit_pct": float(100.0 * (b2 + b4) / active),
                "mean_total_kb": float(statistics.mean(float(s["total_sim_bytes"]) / 1024.0 for s in hc_runs)),
            }
        )

    # 3. Energy-binding WISDM reliability & on-air waste table across all 6 regimes
    wisdm_waste_rows: list[dict[str, Any]] = []
    for r_key in regime_order:
        for method in ("heterocomp", "stc_capped_gr_02", "stc_best_val", "topk2_capped_gr_05"):
            w_runs = [
                mp[method][0]
                for (rs, tr, al, ds, _sd), mp in cells_90.items()
                if (rs, tr, al) == r_key and ds == "wisdm" and method in mp
            ]
            if not w_runs:
                continue
            wisdm_waste_rows.append(
                {
                    "regime": REGIME_LABELS[r_key],
                    "method": method,
                    "n_runs": len(w_runs),
                    "abstained_pct": float(statistics.mean(float(s.get("abstained_pct", 0.0)) for s in w_runs)),
                    "lost_pct": float(statistics.mean(float(s.get("lost_pct", 0.0)) for s in w_runs)),
                    "energy_drop_pct": float(statistics.mean(float(s.get("energy_drop_pct", 0.0)) for s in w_runs)),
                    "wasted_kb_mean": float(
                        statistics.mean(float(s.get("on_air_cutoff_wasted_bytes", 0)) / 1024.0 for s in w_runs)
                    ),
                    "mean_energy_j": float(statistics.mean(float(s.get("mean_sim_energy_j", 0.0)) for s in w_runs)),
                }
            )

    # 4. Paired component ablations (9 pairs: track_b alpha=0.1, seeds [13, 29, 47])
    ab_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for job, summary, _rrows in block_records["ablations"]:
        ab_map.setdefault((job.variant_name, job.dataset, job.seed), {})["ab"] = summary
    hc_ref_map: dict[tuple[str, int], tuple[dict[str, Any], list[dict[str, Any]]]] = {
        (ds, sd): mp["heterocomp"]
        for (rs, tr, al, ds, sd), mp in cells_90.items()
        if rs == "100kbps_tight" and tr == "track_b" and al == 0.1 and sd in (13, 29, 47) and "heterocomp" in mp
    }
    ablation_variants = [str(v["name"]) for v in cfg["p2_evidence"]["ablation_variants"]]
    ablation_rows: list[dict[str, Any]] = []
    for var in ablation_variants:
        t_diffs: list[float] = []
        v_diffs: list[float] = []
        ab_b1_vals: list[float] = []
        hc_b1_vals: list[float] = []
        ab_kb_vals: list[float] = []
        hc_kb_vals: list[float] = []
        ab_abst_vals: list[float] = []
        hc_abst_vals: list[float] = []
        for (ds, sd), (s_hc, _r_hc) in sorted(hc_ref_map.items()):
            s_ab = ab_map[(var, ds, sd)]["ab"]
            t_diffs.append(float(s_hc["final_test_score"]) - float(s_ab["final_test_score"]))
            v_diffs.append(float(s_hc["final_val_score"]) - float(s_ab["final_val_score"]))
            ab_b1_vals.append(float(s_ab["bit_1_pct"]))
            hc_b1_vals.append(float(s_hc["bit_1_pct"]))
            ab_kb_vals.append(float(s_ab["total_sim_bytes"]) / 1024.0)
            hc_kb_vals.append(float(s_hc["total_sim_bytes"]) / 1024.0)
            ab_abst_vals.append(float(s_ab.get("abstained_pct", 0.0)))
            hc_abst_vals.append(float(s_hc.get("abstained_pct", 0.0)))
        t_stats = paired_t_ci(t_diffs)
        b_ci = paired_bootstrap_ci(t_diffs, n_resamples=10000, seed=13)
        ablation_rows.append(
            {
                "variant": var,
                "n_pairs": len(t_diffs),
                "full_minus_variant_test_mean": float(t_stats["mean"]),
                "full_minus_variant_test_p": float(t_stats["p_value"]),
                "boot_ci_low": float(b_ci["ci_low"]),
                "boot_ci_high": float(b_ci["ci_high"]),
                "full_minus_variant_val_mean": float(statistics.mean(v_diffs)),
                "full_bit_1_pct_mean": float(statistics.mean(hc_b1_vals)),
                "variant_bit_1_pct_mean": float(statistics.mean(ab_b1_vals)),
                "variant_bit_1_pct_min": float(min(ab_b1_vals)),
                "variant_bit_1_pct_max": float(max(ab_b1_vals)),
                "full_bit_1_pct_min": float(min(hc_b1_vals)),
                "full_bit_1_pct_max": float(max(hc_b1_vals)),
                "full_kb_mean": float(statistics.mean(hc_kb_vals)),
                "variant_kb_mean": float(statistics.mean(ab_kb_vals)),
                "variant_abstained_pct_mean": float(statistics.mean(ab_abst_vals)),
            }
        )

    # 5. Bidirectional int8_dl table (9 pairs: track_b alpha=0.1, seeds [13, 29, 47])
    int8_map: dict[tuple[str, str, int], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for job, summary, rrows in block_records["int8_dl"]:
        int8_map[(job.method, job.dataset, job.seed)] = (summary, rrows)

    fp32_vs_int8_diffs: list[float] = []
    updown_ratios: list[float] = []
    hc_vs_sbv_int8_up_wins = 0
    hc_vs_sbv_int8_updn_wins = 0
    hc_vs_sbv_int8_up_diffs: list[float] = []
    hc_vs_sbv_int8_updn_diffs: list[float] = []

    for (ds, sd), (s_fp32, _r_fp32) in sorted(hc_ref_map.items()):
        s_hc_i8, r_hc_i8 = int8_map[("heterocomp", ds, sd)]
        s_sbv_i8, r_sbv_i8 = int8_map[("stc_best_val", ds, sd)]
        fp32_vs_int8_diffs.append(float(s_hc_i8["final_test_score"]) - float(s_fp32["final_test_score"]))
        updown_ratios.append(
            float(s_fp32["total_sim_up_plus_down_bytes"]) / max(1.0, float(s_hc_i8["total_sim_up_plus_down_bytes"]))
        )
        # Matched uplink bytes
        b_up = min(int(s_hc_i8["total_sim_bytes"]), int(s_sbv_i8["total_sim_bytes"]))
        d_up = score_at_byte_budget(r_hc_i8, b_up, score_key="ema_score") - score_at_byte_budget(
            r_sbv_i8, b_up, score_key="ema_score"
        )
        hc_vs_sbv_int8_up_diffs.append(d_up)
        if d_up > 0.0:
            hc_vs_sbv_int8_up_wins += 1
        # Matched Up+Down bytes (compute round-aligned cum up+down)
        hc_updn = [
            {"sim_cum_bytes": int(r["sim_cum_bytes"]) + int(r["sim_cum_downlink_bytes"]), "ema_score": r["ema_score"]}
            for r in r_hc_i8
        ]
        sbv_updn = [
            {"sim_cum_bytes": int(r["sim_cum_bytes"]) + int(r["sim_cum_downlink_bytes"]), "ema_score": r["ema_score"]}
            for r in r_sbv_i8
        ]
        b_updn = min(int(s_hc_i8["total_sim_up_plus_down_bytes"]), int(s_sbv_i8["total_sim_up_plus_down_bytes"]))
        d_updn = score_at_byte_budget(hc_updn, b_updn, score_key="ema_score") - score_at_byte_budget(
            sbv_updn, b_updn, score_key="ema_score"
        )
        hc_vs_sbv_int8_updn_diffs.append(d_updn)
        if d_updn > 0.0:
            hc_vs_sbv_int8_updn_wins += 1

    int8_summary = {
        "n_pairs": len(fp32_vs_int8_diffs),
        "int8_minus_fp32_test": paired_t_ci(fp32_vs_int8_diffs),
        "up_plus_down_ratio_min": float(min(updown_ratios)),
        "up_plus_down_ratio_max": float(max(updown_ratios)),
        "up_plus_down_ratio_mean": float(statistics.mean(updown_ratios)),
        "matched_uplink_vs_stc_best_val_wins": hc_vs_sbv_int8_up_wins,
        "matched_uplink_vs_stc_best_val_stats": paired_t_ci(hc_vs_sbv_int8_up_diffs),
        "matched_up_plus_down_vs_stc_best_val_wins": hc_vs_sbv_int8_updn_wins,
        "matched_up_plus_down_vs_stc_best_val_stats": paired_t_ci(hc_vs_sbv_int8_updn_diffs),
    }

    total_runs = sum(len(v) for v in block_records.values())
    anchors_path = ROOT_DIR / "experiments" / "p2_val_anchors.json"
    cent_path = ROOT_DIR / "experiments" / "p2_centralized_val_ref.json"
    return {
        "schema_version": MASTER_SUMMARY_SCHEMA,
        "total_runs": total_runs,
        "block_run_counts": {k: len(v) for k, v in block_records.items()},
        "grand_90_cell_pairwise": pairwise_90,
        "grand_90_cell_minimax_regret": minimax_90,
        "precision_escalation": precision_rows,
        "wisdm_reliability_and_waste": wisdm_waste_rows,
        "component_ablations_9pairs": ablation_rows,
        "bidirectional_int8_dl_9pairs": int8_summary,
        "anchors_file_present": anchors_path.is_file(),
        "centralized_val_ref_present": cent_path.is_file(),
    }


def render_master_markdown(ms: dict[str, Any]) -> str:
    """Render clean publication-ready Markdown summary for all 633 P2 Test runs."""
    lines = [
        "# Protocol v7 P2 Master Summary (`633 / 633` Test Runs)",
        "",
        f"- **Total Verified Runs:** **{ms['total_runs']}** (`main`: {ms['block_run_counts']['main']}, "
        f"`radios`: {ms['block_run_counts']['radios']}, `alpha05`: {ms['block_run_counts']['alpha05']}, "
        f"`rc_non_iid`: {ms['block_run_counts']['rc_non_iid']}, `ablations`: {ms['block_run_counts']['ablations']}, "
        f"`int8_dl`: {ms['block_run_counts']['int8_dl']})",
        "- **Frozen References:** `experiments/p2_val_anchors.json`, `experiments/p2_centralized_val_ref.json`, "
        "`experiments/stc_best_val_frozen.json`",
        "",
        "## 1. Grand 90-Cell Cross-Regime Table (`main` + `radios` + `alpha05` + `rc_non_iid` = `570` Runs)",
        "",
        "| Baseline Comparator | Cells | Matched-Byte Val Wins | Mean Diff (pp) | Bootstrap 95% CI (pp) | Paired `t` `p` | Final Test Wins | Final Test Diff (pp) | Test `p` |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in ms["grand_90_cell_pairwise"]:
        lines.append(
            f"| `{r['baseline']}` | {r['n_cells']} | **{r['matched_val_wins']}/{r['n_cells']}** | "
            f"{r['matched_val_mean_diff'] * 100:+.2f} | "
            f"[{r['matched_val_boot_ci_low'] * 100:+.2f}, {r['matched_val_boot_ci_high'] * 100:+.2f}] | "
            f"{r['matched_val_p_value']:.2e} | {r['final_test_wins']}/{r['n_cells']} | "
            f"{r['final_test_mean_diff'] * 100:+.2f} | {r['final_test_p_value']:.2e} |"
        )

    lines.extend(
        [
            "",
            "### Pooled Minimax Regret Across All `90` Cells (`regret = max_static - method` at 4-Way Common Bytes)",
            "",
            "| Method | Cells | Mean Regret | Max (Worst-Case) Regret |",
            "|---|---:|---:|---:|",
        ]
    )
    for m, st in ms["grand_90_cell_minimax_regret"].items():
        lines.append(f"| `{m}` | {st['n_cells']} | {st['mean_regret']:+.4f} | {st['max_regret']:+.4f} |")

    lines.extend(
        [
            "",
            "## 2. Monotonic Online Precision Escalation (`heterocomp` Mean Bit-Width Mix)",
            "",
            "| Regime | Runs | `1-bit` % | `2-bit` % | `4-bit` % | `No-Update` % | Active Multi-Bit (`2b+4b`) % | Mean Total KB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in ms["precision_escalation"]:
        lines.append(
            f"| {r['regime']} | {r['n_runs']} | {r['bit_1_pct']:.2f}% | {r['bit_2_pct']:.2f}% | "
            f"{r['bit_4_pct']:.2f}% | {r['no_update_pct']:.2f}% | {r['active_multibit_pct']:.2f}% | "
            f"{r['mean_total_kb']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Energy-Binding `wisdm` Reliability & On-Air Waste",
            "",
            "| Regime | Method | Runs | Abstain % | Lost % | Energy Drop % | Wasted KB | Mean Energy (J) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in ms["wisdm_reliability_and_waste"]:
        lines.append(
            f"| {r['regime']} | `{r['method']}` | {r['n_runs']} | {r['abstained_pct']:.2f}% | "
            f"{r['lost_pct']:.2f}% | {r['energy_drop_pct']:.2f}% | {r['wasted_kb_mean']:.1f} | "
            f"{r['mean_energy_j']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Paired Component Ablations (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`)",
            "",
            "| Variant | Pairs | `Full - Variant` Test (pp) | Bootstrap 95% CI (pp) | `p` | Full `1b` % [min–max] | Variant `1b` % [min–max] | Full KB | Variant KB | Variant Abstain % |",
            "|---|---:|---:|---|---:|---|---|---:|---:|---:|",
        ]
    )
    for r in ms["component_ablations_9pairs"]:
        lines.append(
            f"| `{r['variant']}` | {r['n_pairs']} | {r['full_minus_variant_test_mean'] * 100:+.2f} | "
            f"[{r['boot_ci_low'] * 100:+.2f}, {r['boot_ci_high'] * 100:+.2f}] | "
            f"{r['full_minus_variant_test_p']:.2e} | "
            f"{r['full_bit_1_pct_mean']:.1f}% [{r['full_bit_1_pct_min']:.1f}–{r['full_bit_1_pct_max']:.1f}] | "
            f"{r['variant_bit_1_pct_mean']:.1f}% [{r['variant_bit_1_pct_min']:.1f}–{r['variant_bit_1_pct_max']:.1f}] | "
            f"{r['full_kb_mean']:.1f} | {r['variant_kb_mean']:.1f} | {r['variant_abstained_pct_mean']:.2f}% |"
        )

    i8 = ms["bidirectional_int8_dl_9pairs"]
    lines.extend(
        [
            "",
            "## 5. Bidirectional `int8_dl` (`9` Pairs, `track_b alpha=0.1`, Seeds `[13, 29, 47]`)",
            "",
            f"- **INT8-DL vs. FP32-DL Final Test (`heterocomp`):** "
            f"**{i8['int8_minus_fp32_test']['mean'] * 100:+.2f} pp** (`p = {i8['int8_minus_fp32_test']['p_value']:.4f}`)",
            f"- **Total `Up+Down` Compression Factor (`FP32-DL / INT8-DL`):** "
            f"**{i8['up_plus_down_ratio_min']:.2f}x–{i8['up_plus_down_ratio_max']:.2f}x** "
            f"(mean **{i8['up_plus_down_ratio_mean']:.2f}x**)",
            f"- **Matched Uplink vs. `stc_best_val_int8dl`:** "
            f"**{i8['matched_uplink_vs_stc_best_val_wins']}/{i8['n_pairs']}** wins, "
            f"**{i8['matched_uplink_vs_stc_best_val_stats']['mean'] * 100:+.2f} pp** "
            f"(`p = {i8['matched_uplink_vs_stc_best_val_stats']['p_value']:.4f}`)",
            f"- **Matched `Up+Down` vs. `stc_best_val_int8dl`:** "
            f"**{i8['matched_up_plus_down_vs_stc_best_val_wins']}/{i8['n_pairs']}** wins, "
            f"**{i8['matched_up_plus_down_vs_stc_best_val_stats']['mean'] * 100:+.2f} pp** "
            f"(`p = {i8['matched_up_plus_down_vs_stc_best_val_stats']['p_value']:.4f}`)",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified 633-run P2 master summary")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "p2_evidence.yaml"))
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--out-md", default=str(ROOT_DIR / "experiments" / "P2_MASTER_SUMMARY.md"))
    parser.add_argument("--out-json", default=str(ROOT_DIR / "experiments" / "p2_master_summary.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    summary = build_master_summary(cfg, Path(args.run_root))
    md = render_master_markdown(summary)
    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
