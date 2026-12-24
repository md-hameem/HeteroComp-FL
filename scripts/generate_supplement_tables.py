"""Generate supplementary LaTeX tables (paper/tables/supp_*.tex) from experiments/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
OUT_DIR = REPO_ROOT / "paper" / "tables"


def _load(name: str) -> Any:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def _tex_esc(s: Any) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        return f"${p:.2e}$"
    return f"{p:.4f}"


def _write(name: str, content: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(REPO_ROOT)}")


def build_s1_clustered_sensitivity(ms: dict[str, Any], cent: list[dict[str, Any]]) -> str:
    lines: list[str] = []

    # 1. Clustered n=5 summary (all 7 baselines)
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-I.1: Primary $n=5$ Seed-Block Clustered Inference (Matched-Byte Val EMA and Final Test, \texttt{HeteroComp} $-$ Baseline)}")
    lines.append(r"\label{tab:supp_clustered}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{l r c r r c r r}")
    lines.append(r"\toprule")
    lines.append(r"Baseline & Cells & MB $\Delta\pm$SD (pp) & MB 95\% CI (pp) & MB Holm $p$ & Test $\Delta\pm$SD (pp) & Test 95\% CI (pp) & Test Holm $p$ \\")
    lines.append(r"\midrule")
    for row in ms["grand_90_cell_pairwise_clustered"]:
        bname = _tex_esc(row["baseline"])
        n_cells = row["n_cells"]
        mv = row["matched_val"]
        ft = row["final_test"]
        lines.append(
            f"{bname} & {n_cells} & "
            f"${mv['mean_diff']*100:+.2f}\\pm{mv['sd']*100:.2f}$ & "
            f"$[{mv['ci_low']*100:+.2f},{mv['ci_high']*100:+.2f}]$ & "
            f"{_fmt_p(mv.get('holm_p_value', mv['p_value']))} & "
            f"${ft['mean_diff']*100:+.2f}\\pm{ft['sd']*100:.2f}$ & "
            f"$[{ft['ci_low']*100:+.2f},{ft['ci_high']*100:+.2f}]$ & "
            f"{_fmt_p(ft.get('holm_p_value', ft['p_value']))} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")
    lines.append("")

    # 2. Leave-one-seed-out and Leave-one-dataset-out for stc_best_val & stc_capped_gr_02
    by_base = {r["baseline"]: r for r in ms["grand_90_cell_pairwise_clustered"]}
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-I.2: Leave-One-Seed-Out and Leave-One-Dataset-Out Sensitivity (Matched-Byte Val EMA, \texttt{HeteroComp} $-$ Baseline)}")
    lines.append(r"\label{tab:supp_sensitivity}")
    lines.append(r"\begin{tabular}{l l r r r | l l r r r}")
    lines.append(r"\toprule")
    lines.append(r"\multicolumn{5}{c|}{vs.\ \texttt{stc\_best\_val}} & \multicolumn{5}{c}{vs.\ \texttt{stc\_capped\_gr\_02}} \\")
    lines.append(r"Split & Held-out & $n_{\text{blk}}$ & $\Delta$ (pp) & $p$ & Split & Held-out & $n_{\text{blk}}$ & $\Delta$ (pp) & $p$ \\")
    lines.append(r"\midrule")

    bv_loso = by_base["stc_best_val"]["matched_val"]["leave_one_seed_out"]
    s2_loso = by_base["stc_capped_gr_02"]["matched_val"]["leave_one_seed_out"]
    for a, b in zip(bv_loso, s2_loso, strict=True):
        lines.append(
            f"LOSO & seed {a['held_out_seed']} & {a['n_blocks']} & ${a['mean_diff']*100:+.2f}$ & {_fmt_p(a['p_value'])} & "
            f"LOSO & seed {b['held_out_seed']} & {b['n_blocks']} & ${b['mean_diff']*100:+.2f}$ & {_fmt_p(b['p_value'])} \\\\"
        )
    lines.append(r"\midrule")
    bv_lodo = by_base["stc_best_val"]["matched_val"]["leave_one_dataset_out"]
    s2_lodo = by_base["stc_capped_gr_02"]["matched_val"]["leave_one_dataset_out"]
    for a, b in zip(bv_lodo, s2_lodo, strict=True):
        lines.append(
            f"LODO & {_tex_esc(a['held_out_dataset'])} & {a['n_blocks']} & ${a['mean_diff']*100:+.2f}$ & {_fmt_p(a['p_value'])} & "
            f"LODO & {_tex_esc(b['held_out_dataset'])} & {b['n_blocks']} & ${b['mean_diff']*100:+.2f}$ & {_fmt_p(b['p_value'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")

    # 3. Centralized Validation Ceilings & Precision Escalation
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-I.3: Centralized Non-FL Validation Ceilings (\texttt{outer\_split\_seed=13})}")
    lines.append(r"\label{tab:supp_cent}")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{l l r l r r}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & Model & Params & Opt. & Best Val & Final Val \\")
    lines.append(r"\midrule")
    for r in cent:
        lines.append(
            f"{_tex_esc(r['dataset'])} & {_tex_esc(r['model'])} & {r['params']:,} & "
            f"{_tex_esc(r['optimizer'])} & {r['best_val_score']:.4f} & {r['final_val_score']:.4f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")
    lines.append("")

    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-I.4: Online Precision Escalation (\texttt{HeteroComp}, 5-Seed Means)}")
    lines.append(r"\label{tab:supp_escalation}")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{l l r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"Regime & Radio & 1b (\%) & 2b (\%) & 4b (\%) & 2b+4b (\%) & KB \\")
    lines.append(r"\midrule")
    for r in ms["precision_escalation"]:
        lines.append(
            f"{_tex_esc(r['regime'])} & {_tex_esc(r['radio_speed'])} & "
            f"{r['bit_1_pct']:.2f} & {r['bit_2_pct']:.2f} & {r['bit_4_pct']:.2f} & "
            f"{r['active_multibit_pct']:.2f} & {r['mean_total_kb']:.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def build_s1_per_stratum() -> str:
    groups = [
        (
            "S-I.5a: Per-Stratum Summary (\\texttt{main} and \\texttt{radios}, 5-Seed Means)",
            "tab:supp_per_stratum_a",
            [("main", "p2_main_report.json"), ("radios", "p2_radios_report.json")],
        ),
        (
            "S-I.5b: Per-Stratum Summary (\\texttt{alpha05} and \\texttt{rc\\_non\\_iid}, 5-Seed Means)",
            "tab:supp_per_stratum_b",
            [("alpha05", "p2_alpha05_report.json"), ("rc\\_non\\_iid", "p2_rc_non_iid_report.json")],
        ),
    ]
    keep_variants = {"heterocomp", "stc_best_val", "stc_capped_gr_02", "topk2_capped_gr_05"}
    out: list[str] = []
    for caption, label, blocks in groups:
        lines: list[str] = [
            r"\begin{table*}[t]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{l l l l l r r r r r r}",
            r"\toprule",
            r"Block & Radio & Track & Dataset & Variant & $\tau$ & Reach & Val EMA & MB Val & Test & Total KB \\",
            r"\midrule",
        ]
        for b_label, fname in blocks:
            data = _load(fname)
            for r in data["rows"]:
                if r["variant"] not in keep_variants:
                    continue
                mb = "--" if r["matched_val_ema_mean"] is None else f"{r['matched_val_ema_mean']:.4f}"
                lines.append(
                    f"{b_label} & {_tex_esc(r['radio_speed'])} & {_tex_esc(r['track'])} & "
                    f"{_tex_esc(r['dataset'])} & {_tex_esc(r['variant'])} & "
                    f"{r['tau']:.4f} & {r['reached_count']}/{r['n_completed']} & "
                    f"{r['val_ema_mean']:.4f} & {mb} & {r['test_mean']:.4f} & {r['total_kb_mean']:.1f} \\\\"
                )
            lines.append(r"\midrule")
        lines.pop()  # drop trailing midrule
        lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
        out.append("\n".join(lines))
    return "\n\n".join(out)


def build_s2_ablations_int8(
    ms: dict[str, Any],
    cb: dict[str, Any],
    cs: dict[str, Any],
) -> str:
    lines: list[str] = []

    # Component ablations (9 pairs)
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-II.1: Paired Component Ablations (9 Pairs, Track~B $\alpha=0.1$, Seeds $\{13,29,47\}$; \texttt{Full} $-$ Variant)}")
    lines.append(r"\label{tab:supp_ablations}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{l r r r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"Variant & Test $\Delta$ (pp) & $p$ & 95\% Boot CI (pp) & Val $\Delta$ (pp) & 1b\% (Var) & Var KB & Abst\% \\")
    lines.append(r"\midrule")
    for r in ms["component_ablations_9pairs"]:
        lines.append(
            f"{_tex_esc(r['variant'])} & ${r['full_minus_variant_test_mean']*100:+.2f}$ & "
            f"{_fmt_p(r['full_minus_variant_test_p'])} & "
            f"$[{r['boot_ci_low']*100:+.2f},{r['boot_ci_high']*100:+.2f}]$ & "
            f"${r['full_minus_variant_val_mean']*100:+.2f}$ & "
            f"{r['variant_bit_1_pct_mean']:.1f} ({r['variant_bit_1_pct_min']:.1f}--{r['variant_bit_1_pct_max']:.1f}) & "
            f"{r['variant_kb_mean']:.1f} & {r['variant_abstained_pct_mean']:.2f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")
    lines.append("")

    # Clipped 2-bit 9-run paired table
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-II.2: Fixed \texttt{heterocomp\_clipped\_2b} Control vs.\ Unclipped Dual-Init 2-Bit (9 Pairs, \texttt{Unclip} $-$ \texttt{Clip})}")
    lines.append(r"\label{tab:supp_clipped2b}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{l r r r r r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & Seed & 2b\% (U) & 2b\% (C) & 4b\% (U) & 4b\% (C) & $\Delta$Val (pp) & $\Delta$MB$_{\text{sim}}$ (pp) & $\Delta$Test (pp) & Clip KB \\")
    lines.append(r"\midrule")
    for r in cb["per_seed"]:
        lines.append(
            f"{_tex_esc(r['dataset'])} & {r['seed']} & "
            f"{r['unclip_sp2b_pct']:.1f} & {r['clip_sp2b_pct']:.1f} & "
            f"{r['unclip_sp4b_pct']:.1f} & {r['clip_sp4b_pct']:.1f} & "
            f"${r['diff_val_ema']*100:+.2f}$ & ${r['diff_mb_sim_val']*100:+.2f}$ & "
            f"${r['diff_test']*100:+.2f}$ & {r['clip_tx_total_bytes']/1024:.1f} \\\\"
        )
    p = cb["pooled_9pairs"]
    lines.append(r"\midrule")
    lines.append(
        f"Pooled (9) & all & {p['unclip_sp2b_mean']:.2f} & {p['clip_sp2b_mean']:.2f} & "
        f"{p['unclip_sp4b_mean']:.2f} & {p['clip_sp4b_mean']:.2f} & "
        f"${p['val_ema_diff']['mean']*100:+.2f}$ ($p={p['val_ema_diff']['p_value']:.4f}$) & "
        f"${p['mb_sim_val_diff']['mean']*100:+.2f}$ ({p['mb_wins']}/9) & "
        f"${p['final_test_diff']['mean']*100:+.2f}$ & -- \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")
    lines.append("")

    # Clipped 2-bit snapshot replay
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-II.3: Identical-Residual Snapshot Replay (\texttt{CLIPPED\_2B\_SNAPSHOT})}")
    lines.append(r"\label{tab:supp_snapshot}")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{l r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"Snapshot & $k$ & $n_{\text{clip}}$ & $\delta_{\text{unclip}}$ & $\delta_{\text{full}}$ & $\Delta\delta$ \\")
    lines.append(r"\midrule")
    for r in cs["rows"]:
        lines.append(
            f"{_tex_esc(r['snapshot'])} & {r['k']} & {r['n_clipped_full_q999']} & "
            f"{r['unclipped']['realized_delta']:.5f} & {r['full_vector_q999']['realized_delta']:.5f} & "
            f"${r['delta_drop_full_minus_unclip']:+.5f}$ \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")
    lines.append("")

    # Bidirectional int8_dl summary
    id8 = ms["bidirectional_int8_dl_9pairs"]
    t = id8["int8_minus_fp32_test"]
    mu = id8["matched_uplink_vs_stc_best_val_stats"]
    mud = id8["matched_up_plus_down_vs_stc_best_val_stats"]
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-II.4: Bidirectional INT8 Downlink Summary (9 Pairs)}")
    lines.append(r"\label{tab:supp_int8dl}")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{l r r r}")
    lines.append(r"\toprule")
    lines.append(r"Comparison & Wins & Mean $\Delta$ (pp) & $p$-value \\")
    lines.append(r"\midrule")
    lines.append(f"INT8 $-$ FP32 DL (Final Test) & -- & ${t['mean']*100:+.2f}$ & {_fmt_p(t['p_value'])} \\\\")
    lines.append(f"Matched Uplink vs.\\ \\texttt{{stc\\_best\\_val}} & {id8['matched_uplink_vs_stc_best_val_wins']}/9 & ${mu['mean']*100:+.2f}$ & {_fmt_p(mu['p_value'])} \\\\")
    lines.append(f"Matched Up+Down vs.\\ \\texttt{{stc\\_best\\_val}} & {id8['matched_up_plus_down_vs_stc_best_val_wins']}/9 & ${mud['mean']*100:+.2f}$ & {_fmt_p(mud['p_value'])} \\\\")
    lines.append(f"Up+Down Reduction Factor & \\multicolumn{{3}}{{r}}{{{id8['up_plus_down_ratio_mean']:.2f}$\\times$ ({id8['up_plus_down_ratio_min']:.2f}$\\times$--{id8['up_plus_down_ratio_max']:.2f}$\\times$)}} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def build_s3_wire_codec(wo: dict[str, Any]) -> str:
    lines: list[str] = []

    # 15 golden vectors
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-III.1: Frozen Golden Wire Vectors (\texttt{WIRE\_OVERHEAD\_REPORT.json}, 15/15 Bit-Exact C11 Parity)}")
    lines.append(r"\label{tab:supp_goldens}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{l l r r r l r r r c}")
    lines.append(r"\toprule")
    lines.append(r"Vector ID & Arm & $b$ & $d$ & $k$ & Index Mode & Wire Bits & Frame B & TCP B & OK \\")
    lines.append(r"\midrule")
    for gv in wo["golden_vectors"]:
        fr = gv["framing"]
        tcp_b = fr.get("tcp_total_bytes", gv["frame_bytes"] + 28)
        ok = "Pass" if gv["all_checks_passed"] else "Fail"
        lines.append(
            f"{_tex_esc(gv['id'])} & {_tex_esc(gv['arm_name'])} & {gv['bit_width']} & "
            f"{gv['d']:,} & {gv['k']:,} & {_tex_esc(gv['index_mode'])} & "
            f"{gv['wire_bits']:,} & {gv['frame_bytes']:,} & {tcp_b:,} & {ok} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")
    lines.append("")

    # Representative sparse supports
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{S-III.2: Representative Sparse Support Index-Coding Savings (Golomb-Rice vs.\ Raw Bitmask and Explicit \texttt{uint16})}")
    lines.append(r"\label{tab:supp_supports}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{r r l r r r r r r}")
    lines.append(r"\toprule")
    lines.append(r"$d$ & $k$ & Pattern & GR Bits & Bitmask Bits & \texttt{uint16} Bits & Mode & vs.\ Mask (\%) & vs.\ \texttt{uint16} (\%) \\")
    lines.append(r"\midrule")
    for s in wo["representative_supports"]:
        lines.append(
            f"{s['d']:,} & {s['k']:,} & {_tex_esc(s['support_pattern'])} & "
            f"{s['golomb_rice_index_bits']:,} & {s['raw_bitmask_index_bits']:,} & "
            f"{s['explicit_uint16_index_bits']:,} & {_tex_esc(s['codec_selected_index_mode'])} & "
            f"{s['gr_savings_vs_bitmask_pct']:.1f} & {s['gr_savings_vs_explicit_uint16_pct']:.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


def build_s4_wisdm_ledger(ms: dict[str, Any]) -> str:
    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{S-IV.1: Complete 24-Row WISDM-W Delivered-Update and Cutoff-Waste Ledger (5-Seed Means)}",
        r"\label{tab:supp_wisdm_ledger}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l l r r r r r r r}",
        r"\toprule",
        r"Regime & Radio & Method & Deliv.\ (\%) & Abst.\ (\%) & Lost (\%) & $E$-Drop (\%) & Total KB & Waste KB & Total+Waste KB \\",
        r"\midrule",
    ]
    for r in ms["wisdm_delivered_update_ledger"]:
        lines.append(
            f"{_tex_esc(r['regime'])} & {_tex_esc(r['radio_speed'])} & {_tex_esc(r['method'])} & "
            f"{r['delivered_pct']:.2f} & {r['abstain_pct']:.2f} & {r['lost_pct']:.2f} & "
            f"{r['energy_drop_pct']:.2f} & {r['total_kb']:.1f} & {r['modeled_cutoff_waste_kb']:.1f} & "
            f"{r['total_plus_waste_kb']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return "\n".join(lines)


def main() -> None:
    ms = _load("p2_master_summary.json")
    cent = _load("p2_centralized_val_ref.json")
    cb = _load("p2_clipped_2b_report.json")
    cs = _load("CLIPPED_2B_SNAPSHOT.json")
    wo = _load("WIRE_OVERHEAD_REPORT.json")

    _write("supp_s1_clustered_sensitivity.tex", build_s1_clustered_sensitivity(ms, cent))
    _write("supp_s1_per_stratum.tex", build_s1_per_stratum())
    _write("supp_s2_ablations_int8.tex", build_s2_ablations_int8(ms, cb, cs))
    _write("supp_s3_wire_codec.tex", build_s3_wire_codec(wo))
    _write("supp_s4_wisdm_ledger.tex", build_s4_wisdm_ledger(ms))


if __name__ == "__main__":
    main()
