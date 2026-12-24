"""Generate complete 804-run supplementary LaTeX tables (Tables S-I..S-XIX) from experiments/*.json."""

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


def build_s1_protocol_prep() -> str:
    ela = _load("edge_leak_audit.json")
    cent = _load("p2_centralized_val_ref.json")
    va = _load("p2_val_anchors.json")
    sb = _load("stc_best_val_frozen.json")
    lines: list[str] = []

    # Table S-I: Fleet Tiers, Radio Profiles & Hyperparameters
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Simulation Fleet Tiers, Radio Profiles, Frozen Controller Hyperparameters, and Run Provenance}",
        r"\label{tab:s1_protocol}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l@{}}",
        r"\toprule",
        r"Category & Parameter / Profile & Exact Specification \\",
        r"\midrule",
        r"Fleet Mix (60/30/10\%) & Tier 1 (ESP32-S3 class) & 50 MFLOP/s effective, 0.5 W active, $E_{\max}=3.0$ J \\",
        r" & Tier 2 (Pi Zero 2 W class) & 1.5 GFLOP/s effective, 1.2 W active, $E_{\max}=8.0$ J \\",
        r" & Tier 3 (Gateway class) & 10.0 GFLOP/s effective, 8.0 W active, $E_{\max}=25.0$ J \\",
        r"Participation $(N,K)$ & Track A (natural) & UCI-HAR $(21,7)$, WISDM-W $(35,12)$, Edge-IIoTset $(10,5)$ \\",
        r" & Track B ($\alpha\in\{0.1,0.5\}$, rc\_non\_iid) & $N=100$, $K=20$ per round; 200 rounds, seeds $\{13,29,47,71,101\}$ \\",
        r"Radio Profiles & \texttt{50kbps\_extreme} / \texttt{100kbps\_tight} & NB-IoT, $T_{\mathrm{access}}=0.05$ s, $T_{\max}=\{1.5,2.0,2.0\}$ s (Tiers 1--3) \\",
        r" & \texttt{250kbps\_loose} & LTE-M, $T_{\mathrm{access}}=0.02$ s, $T_{\max}=\{2.0,2.5,2.5\}$ s (Tiers 1--3) \\",
        r"CSI & Log-normal error & $\sigma=0.20$, backoff $\beta=0.90$ (theo.\ 50.00\% raw / 29.92\% post-backoff) \\",
        r"Controller & Frozen operating point & $\lambda_{\mathrm{rd}}=32.0$ ($\lambda_{\mathrm{bpp}}=1.0$), $\gamma=0.9$, $\delta_{\min}=0.05$, $S=15$, batch $32$ \\",
        r"Provenance & \texttt{prep\_val} / anchors SHA-256 & \texttt{" + va["protocol_sha256"][:32] + r"...} (132 prep + 633 test + 39 ctrl = 804 runs) \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ])

    # Table S-II: Dataset & Leakage Audit + Centralized Ceilings
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dataset Specifications, Edge-IIoTset Serialization-Leakage Audit, and Centralized Non-FL Validation Ceilings}",
        r"\label{tab:s2_datasets}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l r l r r r@{}}",
        r"\toprule",
        r"Dataset & Model & Params ($d$) & Optimizer / Split & Best Val & Final Val & Key Audit Metric \\",
        r"\midrule",
    ])
    for r in cent:
        note = "--"
        if r["dataset"] == "edge_iiot" and "SGD" in r["optimizer"].upper():
            note = (
                f"Dedup $-${ela['dedup_removed']:,} rows; "
                f"1-feat canary {ela['top5_before'][0]['nb_acc_before']:.4f}$\\to${ela['top5_before'][0]['nb_acc_after']:.4f}"
            )
        elif r["dataset"] == "edge_iiot":
            note = (
                f"46-feat NB {ela['canary_gnb_46f_before']:.4f}$\\to${ela['canary_gnb_46f_after']:.4f}; "
                f"mixed abs.\\ cols {ela['mixed_absence_cols_before_count']}$\\to${ela['mixed_absence_cols_after_count']}; "
                f"cross-dup={ela['cross_split_exact_duplicates_after']}"
            )
        elif r["dataset"] == "uci_har" and "SGD" in r["optimizer"].upper():
            note = "21/4/5 disjoint subjects; 561 features"
        elif r["dataset"] == "wisdm" and "SGD" in r["optimizer"].upper():
            note = "35/8/8 disjoint subjects; 20 Hz, 8 ch"
        lines.append(
            f"{_tex_esc(r['dataset'])} & {_tex_esc(r['model'])} & {r['params']:,} & "
            f"{_tex_esc(r['optimizer'])} & {r['best_val_score']:.4f} & {r['final_val_score']:.4f} & {note} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-III: prep_val Anchors & Frozen STC-Best-Val
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete Validation-Only Preparation Summary (\texttt{prep\_val}, 132 Runs): Frozen \texttt{fedavg\_ref} Targets and Selected STC-Best-Val Arms}",
        r"\label{tab:s3_prep_val}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r | l l r r r@{}}",
        r"\toprule",
        r"\multicolumn{3}{c|}{\texttt{fedavg\_ref} Anchors (60 runs, 5 seeds)} & \multicolumn{5}{c}{STC-Best-Val Validation Selection (72 grid runs, seed 13)} \\",
        r"Stratum & Mean $A_{\mathrm{ref}}$ & Frozen $\tau_{d,\alpha}$ & Dataset $|$ Track & Arm & $(k/d, b)$ & Final Val & Sim KB \\",
        r"\midrule",
    ])
    anchor_items = sorted(va["anchors"].items())
    sel_items = sorted(sb["selected"].items())
    n_rows = max(len(anchor_items), len(sel_items))
    for i in range(n_rows):
        if i < len(anchor_items):
            ak, av = anchor_items[i]
            left = f"{_tex_esc(ak)} & {av['mean_a_ref_val']:.4f} & {av['mean_tau']:.4f}"
        else:
            left = "& &"
        if i < len(sel_items):
            sk, sv = sel_items[i]
            right = (
                f"{_tex_esc(sk)} & {_tex_esc(sv['arm_tag'])} & "
                f"({sv['ratio']*100:.0f}\\%, {sv['bit_width']}b) & "
                f"{sv['final_val_score']:.4f} & {sv['total_sim_bytes']/1024:.1f}"
            )
        else:
            right = "& & & &"
        lines.append(f"{left} & {right} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return "\n".join(lines)


def build_s2_cross_regime() -> str:
    ms = _load("p2_master_summary.json")
    scr = _load("p2_stc02_screened_report.json")
    lines: list[str] = []

    byte_ratios = {
        "stc_best_val": r"0.635$\times$",
        "topk2_capped_gr_05": r"0.482$\times$",
        "stc_capped_gr_02": r"1.044$\times$",
        "stc_capped_gr": r"0.539$\times$",
        "dense_sign_ef": r"0.236$\times$",
        "anycost_rate_map": r"0.125$\times$",
        "fedsparq": r"0.059$\times$",
    }
    reg_map = ms["grand_90_cell_minimax_regret"]

    # Table S-IV: Primary n=5 clustered inference
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Primary $n=5$ Seed-Block Clustered Inference (All 7 Baselines, Holm-Bonferroni Adjusted; \texttt{HeteroComp} $-$ Baseline)}",
        r"\label{tab:s4_clustered}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r c r r c r r r r@{}}",
        r"\toprule",
        r"Baseline & Cells & MB $\Delta\pm$SD (pp) & MB 95\% CI & MB Holm $p$ & Bytes Ratio & Max Regret & Test $\Delta\pm$SD (pp) & Test 95\% CI & Test Holm $p$ \\",
        r"\midrule",
    ])
    for row in ms["grand_90_cell_pairwise_clustered"]:
        mv = row["matched_val"]
        ft = row["final_test"]
        k = row["baseline"]
        mr = f"{reg_map[k]['max_regret']:+.4f}" if k in reg_map else "--"
        lines.append(
            f"{_tex_esc(k)} & {row['n_cells']} & "
            f"${mv['mean_diff']*100:+.2f}\\pm{mv['sd']*100:.2f}$ & "
            f"$[{mv['ci_low']*100:+.2f},{mv['ci_high']*100:+.2f}]$ & "
            f"{_fmt_p(mv.get('holm_p_value', mv['p_value']))} & "
            f"{byte_ratios.get(k, '--')} & {mr} & "
            f"${ft['mean_diff']*100:+.2f}\\pm{ft['sd']*100:.2f}$ & "
            f"$[{ft['ci_low']*100:+.2f},{ft['ci_high']*100:+.2f}]$ & "
            f"{_fmt_p(ft.get('holm_p_value', ft['p_value']))} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\emph{{HeteroComp (ours) regret}} & 90 & -- & -- & -- & -- & "
        f"{reg_map['heterocomp']['max_regret']:+.4f} & -- & -- & -- \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-V: LOSO & LODO sensitivity
    by_base = {r["baseline"]: r for r in ms["grand_90_cell_pairwise_clustered"]}
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Leave-One-Seed-Out (LOSO) and Leave-One-Dataset-Out (LODO) Sensitivity (Matched-Byte Val EMA)}",
        r"\label{tab:s5_sensitivity}",
        r"\begin{tabular}{@{}l l r r r | l l r r r@{}}",
        r"\toprule",
        r"\multicolumn{5}{c|}{vs.\ STC-Best-Val} & \multicolumn{5}{c}{vs.\ STC-2\%} \\",
        r"Split & Held-out & $n_{\text{blk}}$ & $\Delta$ (pp) & $p$ & Split & Held-out & $n_{\text{blk}}$ & $\Delta$ (pp) & $p$ \\",
        r"\midrule",
    ])
    for a, b in zip(
        by_base["stc_best_val"]["matched_val"]["leave_one_seed_out"],
        by_base["stc_capped_gr_02"]["matched_val"]["leave_one_seed_out"],
        strict=True,
    ):
        lines.append(
            f"LOSO & seed {a['held_out_seed']} & {a['n_blocks']} & ${a['mean_diff']*100:+.2f}$ & {_fmt_p(a['p_value'])} & "
            f"LOSO & seed {b['held_out_seed']} & {b['n_blocks']} & ${b['mean_diff']*100:+.2f}$ & {_fmt_p(b['p_value'])} \\\\"
        )
    lines.append(r"\midrule")
    for a, b in zip(
        by_base["stc_best_val"]["matched_val"]["leave_one_dataset_out"],
        by_base["stc_capped_gr_02"]["matched_val"]["leave_one_dataset_out"],
        strict=True,
    ):
        lines.append(
            f"LODO & {_tex_esc(a['held_out_dataset'])} & {a['n_blocks']} & ${a['mean_diff']*100:+.2f}$ & {_fmt_p(a['p_value'])} & "
            f"LODO & {_tex_esc(b['held_out_dataset'])} & {b['n_blocks']} & ${b['mean_diff']*100:+.2f}$ & {_fmt_p(b['p_value'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    # Tables S-VIa..d: ALL methods across all 4 blocks
    block_defs = [
        ("main", "p2_main_report.json", "tab:s6a_main", "Complete Per-Stratum Results: \\texttt{main} Block (240 Runs, 100~kbps, All 8 Methods)"),
        ("radios", "p2_radios_report.json", "tab:s6b_radios", "Complete Per-Stratum Results: \\texttt{radios} Block (150 Runs, 50 \\& 250~kbps, All 5 Methods)"),
        ("alpha05", "p2_alpha05_report.json", "tab:s6c_alpha05", "Complete Per-Stratum Results: \\texttt{alpha05} Block (120 Runs, $\\alpha=0.5$, All 8 Methods)"),
        ("rc_non_iid", "p2_rc_non_iid_report.json", "tab:s6d_rc", "Complete Per-Stratum Results: \\texttt{rc\\_non\\_iid} Block (60 Runs, All 4 Methods)"),
    ]
    for _bname, fname, lbl, cap in block_defs:
        data = _load(fname)
        lines.extend([
            r"\begin{table*}[t]",
            r"\centering",
            f"\\caption{{{cap}}}",
            f"\\label{{{lbl}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}l l l l r r r r r r r r r@{}}",
            r"\toprule",
            r"Radio & Track & Dataset & Method & Reach & B2T (KB) & Val EMA & MB Val & Test & Total KB & Abst\% & Lost\% & Waste KB \\",
            r"\midrule",
        ])
        for r in data["rows"]:
            b2t = "NR" if r["b2t_median_kb"] is None else f"{r['b2t_median_kb']:.0f}"
            mb = "--" if r["matched_val_ema_mean"] is None else f"{r['matched_val_ema_mean']:.4f}"
            lines.append(
                f"{_tex_esc(r['radio_speed'])} & {_tex_esc(r['track'])} & {_tex_esc(r['dataset'])} & "
                f"{_tex_esc(r['variant'])} & {r['reached_count']}/{r['n_completed']} & {b2t} & "
                f"{r['val_ema_mean']:.4f} & {mb} & {r['test_mean']:.4f} & {r['total_kb_mean']:.1f} & "
                f"{r['abstained_pct']:.2f} & {r['lost_pct']:.2f} & {r['wasted_kb_mean']:.1f} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-VII: 30-run stc_capped_gr_02_screened control
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 30-Run Screened Static Control (\texttt{stc\_capped\_gr\_02\_screened}) vs.\ STC-2\% and HeteroComp (Track~B $\alpha=0.1$, 50 \& 100~kbps)}",
        r"\label{tab:s7_screened}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l r r r r r r r r r r r@{}}",
        r"\toprule",
        r"Radio & Dataset & Method & Val EMA & Test & Deliv.\ (\%) & Abst\% & Lost\% & $E$-Drop\% & Legacy KB & TxTot KB & Payload KB & Ctrl KB & Waste KB \\",
        r"\midrule",
    ])
    for r in scr["rows"]:
        deliv = max(0.0, 100.0 - r["abstain_pct"] - r["lost_pct"] - r["edrop_pct"])
        tx_s = f"{r['tx_total_kb']:.1f}" if "tx_total_kb" in r else "--"
        pl_s = f"{r['payload_kb']:.1f}" if "payload_kb" in r else "--"
        ct_s = f"{r['control_kb']:.1f}" if "control_kb" in r else "--"
        lines.append(
            f"{_tex_esc(r['radio'])} & {_tex_esc(r['dataset'])} & {_tex_esc(r['method'])} & "
            f"{r['val_ema']:.4f} & {r['test']:.4f} & {deliv:.2f} & "
            f"{r['abstain_pct']:.2f} & {r['lost_pct']:.2f} & {r['edrop_pct']:.2f} & "
            f"{r['kb']:.1f} & {tx_s} & {pl_s} & {ct_s} & {r['wasted_kb']:.1f} \\\\"
        )
    hv = scr["hc_vs_screened_val"]
    ht = scr["hc_vs_screened_test"]
    lines.extend([
        r"\midrule",
        f"\\multicolumn{{14}}{{@{{}}l}}{{\\footnotesize Paired (30 cells, unadj.): HeteroComp $-$ STC-2\\%-Scr: MB {hv['wins']}/30 (${hv['mean']*100:+.2f}$~pp, $p={hv['p_value']:.4f}$); Test {ht['wins']}/30 (${ht['mean']*100:+.2f}$~pp, $p={ht['p_value']:.4f}$). ``--'' marks legacy summary rows predating split-ledger logging.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ])

    # Table S-VIII: 24-row WISDM-W reliability ledger
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 24-Row WISDM-W Delivered-Update and Cutoff-Waste Ledger (5-Seed Means)}",
        r"\label{tab:s8_wisdm_ledger}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l r r r r r r r@{}}",
        r"\toprule",
        r"Regime & Radio & Method & Deliv.\ (\%) & Abst.\ (\%) & Lost (\%) & $E$-Drop (\%) & Total KB & Waste KB & Total+Waste KB \\",
        r"\midrule",
    ])
    for r in ms["wisdm_delivered_update_ledger"]:
        lines.append(
            f"{_tex_esc(r['regime'])} & {_tex_esc(r['radio_speed'])} & {_tex_esc(r['method'])} & "
            f"{r['delivered_pct']:.2f} & {r['abstain_pct']:.2f} & {r['lost_pct']:.2f} & "
            f"{r['energy_drop_pct']:.2f} & {r['total_kb']:.1f} & {r['modeled_cutoff_waste_kb']:.1f} & "
            f"{r['total_plus_waste_kb']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-IX: Precision escalation across 6 regimes
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Online Precision Mix Across All Six Regimes (\texttt{HeteroComp}, 5-Seed Means)}",
        r"\label{tab:s9_escalation}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l l r r r r r@{}}",
        r"\toprule",
        r"Regime & Radio & 1b (\%) & 2b (\%) & 4b (\%) & 2b+4b (\%) & KB \\",
        r"\midrule",
    ])
    for r in ms["precision_escalation"]:
        lines.append(
            f"{_tex_esc(r['regime'])} & {_tex_esc(r['radio_speed'])} & "
            f"{r['bit_1_pct']:.2f} & {r['bit_2_pct']:.2f} & {r['bit_4_pct']:.2f} & "
            f"{r['active_multibit_pct']:.2f} & {r['mean_total_kb']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    return "\n".join(lines)


def build_s3_ablations() -> str:
    ms = _load("p2_master_summary.json")
    ab = _load("p2_ablations_report.json")
    cb = _load("p2_clipped_2b_report.json")
    cs = _load("CLIPPED_2B_SNAPSHOT.json")
    lines: list[str] = []

    # Table S-X: Pooled & per-dataset ablations
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Component Ablations: Pooled 9-Pair Summary (\texttt{Full} $-$ Variant) and Per-Dataset Breakdown (Track~B $\alpha=0.1$, Seeds $\{13,29,47\}$)}",
        r"\label{tab:s10_ablations}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r@{}}",
        r"\toprule",
        r"Variant & Test $\Delta$ (pp) & $p$ & 95\% Boot CI (pp) & Val $\Delta$ (pp) & 1b\% (Min--Max) & Var KB & Abst\% \\",
        r"\midrule",
    ])
    for r in ms["component_ablations_9pairs"]:
        lines.append(
            f"{_tex_esc(r['variant'])} & ${r['full_minus_variant_test_mean']*100:+.2f}$ & "
            f"{_fmt_p(r['full_minus_variant_test_p'])} & "
            f"$[{r['boot_ci_low']*100:+.2f},{r['boot_ci_high']*100:+.2f}]$ & "
            f"${r['full_minus_variant_val_mean']*100:+.2f}$ & "
            f"{r['variant_bit_1_pct_mean']:.1f} ({r['variant_bit_1_pct_min']:.1f}--{r['variant_bit_1_pct_max']:.1f}) & "
            f"{r['variant_kb_mean']:.1f} & {r['variant_abstained_pct_mean']:.2f} \\\\"
        )
    mr_main = _load("p2_main_report.json")
    hc_ref = {
        r["dataset"]: r
        for r in mr_main["rows"]
        if r["track"] == "track_b" and r["variant"] == "heterocomp"
    }
    lines.extend([
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Per-dataset all-6-variant breakdown (ablation 3-seed means + 5-seed \texttt{Full} reference):}} \\",
        r"Dataset & Variant & Val EMA & MB Val & Final Test & Total KB & Abst\% & Lost\% \\",
        r"\midrule",
    ])
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        ref = hc_ref[ds]
        mb_r = "--" if ref["matched_val_ema_mean"] is None else f"{ref['matched_val_ema_mean']:.4f}"
        lines.append(
            f"{_tex_esc(ds)} & Full (5-seed ref.) & {ref['val_ema_mean']:.4f} & "
            f"{mb_r} & {ref['test_mean']:.4f} & {ref['total_kb_mean']:.1f} & "
            f"{ref['abstained_pct']:.2f} & {ref['lost_pct']:.2f} \\\\"
        )
        for r in sorted((x for x in ab["rows"] if x["dataset"] == ds), key=lambda z: z["variant"]):
            mb = "--" if r["matched_val_ema_mean"] is None else f"{r['matched_val_ema_mean']:.4f}"
            lines.append(
                f"{_tex_esc(r['dataset'])} & {_tex_esc(r['variant'])} & {r['val_ema_mean']:.4f} & "
                f"{mb} & {r['test_mean']:.4f} & {r['total_kb_mean']:.1f} & "
                f"{r['abstained_pct']:.2f} & {r['lost_pct']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-XI: 9-run clipped-2b
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fixed \texttt{heterocomp\_clipped\_2b} Control vs.\ Unclipped Dual-Init 2-Bit (9 Pairs, \texttt{Unclip} $-$ \texttt{Clip})}",
        r"\label{tab:s11_clipped2b}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r r r@{}}",
        r"\toprule",
        r"Dataset & Seed & 2b\% (U) & 2b\% (C) & 4b\% (U) & 4b\% (C) & $\Delta$Val (pp) & $\Delta$MB$_{\text{sim}}$ (pp) & $\Delta$Test (pp) & Clip KB \\",
        r"\midrule",
    ])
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
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-XII: Snapshot replay
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Identical-Residual Snapshot Replay (Full-Vector 99.9\% Clipping vs.\ Unclipped Dual-Init 2-Bit)}",
        r"\label{tab:s12_snapshot}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r@{}}",
        r"\toprule",
        r"Snapshot & $k$ & $n_{\text{clip}}$ & $\delta_{\text{unclip}}$ & $\delta_{\text{full}}$ & $\Delta\delta$ \\",
        r"\midrule",
    ])
    for r in cs["rows"]:
        lines.append(
            f"{_tex_esc(r['snapshot'])} & {r['k']} & {r['n_clipped_full_q999']} & "
            f"{r['unclipped']['realized_delta']:.5f} & {r['full_vector_q999']['realized_delta']:.5f} & "
            f"${r['delta_drop_full_minus_unclip']:+.5f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])

    # Table S-XIII: Bidirectional INT8 downlink (per-dataset + pooled)
    id8_rep = _load("p2_int8_dl_report.json")
    id8 = ms["bidirectional_int8_dl_9pairs"]
    t = id8["int8_minus_fp32_test"]
    mu = id8["matched_uplink_vs_stc_best_val_stats"]
    mud = id8["matched_up_plus_down_vs_stc_best_val_stats"]
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Bidirectional Symmetric INT8 Downlink Results (9 Pairs, 18 Runs)}",
        r"\label{tab:s13_int8dl}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l l r r r@{}}",
        r"\toprule",
        r"Dataset / Comparison & Variant & Val / Wins & Test / $\Delta$ & Up+Down KB / $p$ \\",
        r"\midrule",
    ])
    for r in id8_rep["rows"]:
        lines.append(
            f"{_tex_esc(r['dataset'])} & {_tex_esc(r['variant'])} & "
            f"{r['val_ema_mean']:.4f} & {r['test_mean']:.4f} & {r['up_plus_down_kb_mean']:.1f} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(f"INT8 $-$ FP32 DL & Test & -- & ${t['mean']*100:+.2f}$ pp & $p={_fmt_p(t['p_value'])}$ \\\\")
    lines.append(f"vs.\\ STC-Best-Val & Matched Up & {id8['matched_uplink_vs_stc_best_val_wins']}/9 & ${mu['mean']*100:+.2f}$ pp & $p={_fmt_p(mu['p_value'])}$ \\\\")
    lines.append(f"vs.\\ STC-Best-Val & Matched Up+Dn & {id8['matched_up_plus_down_vs_stc_best_val_wins']}/9 & ${mud['mean']*100:+.2f}$ pp & $p={_fmt_p(mud['p_value'])}$ \\\\")
    lines.append(f"Up+Down Ratio & Mean (Range) & \\multicolumn{{3}}{{r}}{{{id8['up_plus_down_ratio_mean']:.2f}$\\times$ ({id8['up_plus_down_ratio_min']:.2f}$\\times$--{id8['up_plus_down_ratio_max']:.2f}$\\times$)}} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    return "\n".join(lines)


def build_s4_wire() -> str:
    wo = _load("WIRE_OVERHEAD_REPORT.json")
    lines: list[str] = []

    # Table S-XIV: HCP3 + Codec byte layout
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exact \texttt{HCP3} TCP Envelope (28~B) and Sparse Codec Frame Byte Layout}",
        r"\label{tab:s14_hcp3}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l r l@{}}",
        r"\toprule",
        r"Layer / Field & Size (B) & Purpose \\",
        r"\midrule",
        r"TCP Prefix & 4 & Big-endian frame length (bytes) \\",
        r"\texttt{HCP3} Magic \& Version & 5 & \texttt{0x48435033} (4 B) + version (1 B) \\",
        r"Round / Client / Replay IDs & 11 & Replay-idempotent server admission \\",
        r"Payload Len + CRC-32 & 8 & Integrity verification (4 B len + 4 B CRC) \\",
        r"\midrule",
        r"Codec Header & 48 & Fixed 384-bit metadata (arm, $d$, $k$, flags) \\",
        r"Scales ($s_a$, optional $s_b$) & 4 / 8 & FP32 scale (+ centroid for Dual-Init 2b) \\",
        r"Index Stream & $\lceil\min(\text{GR}, d)/8\rceil$ & Lossless Golomb-Rice or raw bitmask \\",
        r"Value Stream + Pad & $\lceil kb/8\rceil$ & Packed $b$-bit codes; zero-padded to byte \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ])

    # Table S-XV: 15 Golden vectors
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Frozen Golden Wire Vectors (15/15 Bit-Exact C11 Host Parity)}",
        r"\label{tab:s15_goldens}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l r r r l r r r c@{}}",
        r"\toprule",
        r"Vector ID & Arm & $b$ & $d$ & $k$ & Index Mode & Wire Bits & Frame B & TCP B & OK \\",
        r"\midrule",
    ])
    for gv in wo["golden_vectors"]:
        fr = gv["framing"]
        tcp_b = fr.get("tcp_total_bytes", gv["frame_bytes"] + 28)
        ok = "Pass" if gv["all_checks_passed"] else "Fail"
        lines.append(
            f"{_tex_esc(gv['id'])} & {_tex_esc(gv['arm_name'])} & {gv['bit_width']} & "
            f"{gv['d']:,} & {gv['k']:,} & {_tex_esc(gv['index_mode'])} & "
            f"{gv['wire_bits']:,} & {gv['frame_bytes']:,} & {tcp_b:,} & {ok} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-XVI: Representative sparse supports
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Representative Sparse Support Index-Coding Savings (Golomb-Rice vs.\ Raw Bitmask and Explicit \texttt{uint16})}",
        r"\label{tab:s16_supports}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}r r l r r r l r r@{}}",
        r"\toprule",
        r"$d$ & $k$ & Pattern & GR Bits & Bitmask Bits & \texttt{uint16} Bits & Mode & vs.\ Mask (\%) & vs.\ \texttt{uint16} (\%) \\",
        r"\midrule",
    ])
    for s in wo["representative_supports"]:
        lines.append(
            f"{s['d']:,} & {s['k']:,} & {_tex_esc(s['support_pattern'])} & "
            f"{s['golomb_rice_index_bits']:,} & {s['raw_bitmask_index_bits']:,} & "
            f"{s['explicit_uint16_index_bits']:,} & {_tex_esc(s['codec_selected_index_mode'])} & "
            f"{s['gr_savings_vs_bitmask_pct']:.1f} & {s['gr_savings_vs_explicit_uint16_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return "\n".join(lines)


def build_s5_embedded_hil() -> str:
    hil = _load("esp32s3_hil_log.json")
    lines: list[str] = []

    # Table S-XVII: C11 core arena & parity
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Portable Zero-\texttt{malloc} C11 Core Verification and Static Arena Footprint (Host GCC 13.2.0)}",
        r"\label{tab:s17_c11}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l r l@{}}",
        r"\toprule",
        r"Check / Arena & Value & Status / Note \\",
        r"\midrule",
        r"Golden codec/wire parity & 15/15 & Bit-exact vs.\ Python \\",
        r"Malformed frame rejection & 4/4 & Trunc., pad, bad CRC-32 \\",
        r"MLP 1-step SGD max $|\Delta w|$ & $7.45\times10^{-9}$ & \texttt{UCIHarMLP}, \texttt{EdgeIIoTMLP} \\",
        r"Internal SRAM arena & 131.5 / 180 KiB & 73.1\% of static budget \\",
        r"PSRAM arena & 3.66 MiB & Static, zero \texttt{malloc} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ])

    # Table S-XXI: 20-round host-loopback HIL event summary
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 20-Round Host-Loopback HIL Event Ledger (\texttt{client\_kind=host\_loopback\_c11\_core}, \texttt{physical\_hardware\_verified=false}; 17 Commits + 3 Decays = 20 Rounds)}",
        r"\label{tab:s18_hil}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}r l r l l l@{}}",
        r"\toprule",
        r"Round & Physical Client Outcome & Accepted B & Replay / Injected Event & EF Update & Server Action \\",
        r"\midrule",
    ])
    for r in hil["rounds"]:
        rnd = r["round"]
        pc = r["physical_client"]
        accepted = bool(pc.get("accepted", False))
        bad_crc = bool(pc.get("bad_crc", False))
        inj_nack = bool(pc.get("injected_nack", False))
        rep_att = bool(pc.get("telemetry", {}).get("replay_attempted", 0))
        fb = pc.get("wire_bytes", 0)
        if bad_crc:
            outcome = "bad-CRC (corrupted)"
            ev = "bad-CRC frame"
            ef_act = "decay $\\gamma e$"
            srv_act = "reject (decay)"
        elif inj_nack:
            outcome = "NACK decay"
            ev = "injected NACK"
            ef_act = "decay $\\gamma e$"
            srv_act = "reject (decay)"
        elif rep_att:
            outcome = "commit + dup replay"
            ev = "replay duplicate"
            ef_act = "commit $r - \\hat{g}$ (no dup)"
            srv_act = "commit + dup rejected"
        elif accepted:
            outcome = "commit (ACK)"
            ev = "normal"
            ef_act = "commit $r - \\hat{g}$"
            srv_act = "commit"
        else:
            outcome = "reject"
            ev = "other"
            ef_act = "decay $\\gamma e$"
            srv_act = "reject"
        lines.append(
            f"{rnd} & {outcome} & {fb} & {ev} & {ef_act} & {srv_act} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    # Table S-XIX: Pending ESP32-S3 silicon slots
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pending Physical \texttt{ESP32-S3-DevKitC-1 N8R8} Silicon Benchmark Slots}",
        r"\label{tab:s19_pending}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l l r@{}}",
        r"\toprule",
        r"Metric / Artifact & Source Command & Value \\",
        r"\midrule",
        r"Static DRAM / IRAM (\texttt{.bss}+\texttt{.data}) & \texttt{idf.py size-components} & \PENDING \\",
        r"Firmware Flash Binary Size & \texttt{idf.py size} & \PENDING \\",
        r"Wi-Fi-Active Min Free Heap & \texttt{esp\_get\_minimum\_free\_heap\_size()} & \PENDING \\",
        r"\texttt{UCIHarMLP} 15-step train (ms) & Serial HIL log (Core~1) & \PENDING \\",
        r"\texttt{EdgeIIoTMLP} 15-step train (ms) & Serial HIL log (Core~1) & \PENDING \\",
        r"Controller + GR encode (ms) & Serial HIL log (Core~1) & \PENDING \\",
        r"End-to-end HCP3 round + ACK RTT (ms) & TCP HIL transcript & \PENDING \\",
        r"20-round physical HIL log & Hardware transcript & \PENDING \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    _write("supp_s1_protocol_prep.tex", build_s1_protocol_prep())
    _write("supp_s2_cross_regime.tex", build_s2_cross_regime())
    _write("supp_s3_ablations.tex", build_s3_ablations())
    _write("supp_s4_wire.tex", build_s4_wire())
    _write("supp_s5_embedded_hil.tex", build_s5_embedded_hil())


if __name__ == "__main__":
    main()
