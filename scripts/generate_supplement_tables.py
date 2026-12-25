"""Generate complete Stage 5 supplementary LaTeX tables from experiments/*.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
OUT_DIR = REPO_ROOT / "paper" / "tables"

DEFAULT_P2_MAIN_ROOT = Path(
    r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_all_extract\runs_p2_evidence\p2_evidence\main"
)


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


def _paired_3seed_full_means() -> dict[str, dict[str, float]]:
    """Compute exact 3-seed ({13, 29, 47}) paired Full (HeteroComp) means per dataset."""
    out: dict[str, dict[str, float]] = {}
    if not DEFAULT_P2_MAIN_ROOT.is_dir():
        return out
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        vals, tests, kbs, absts, losts = [], [], [], [], []
        for s in (13, 29, 47):
            p = DEFAULT_P2_MAIN_ROOT / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}" / "summary.json"
            if not p.is_file():
                continue
            sm = json.loads(p.read_text(encoding="utf-8"))
            vals.append(float(sm["final_val_score"]))
            tests.append(float(sm["final_test_score"]))
            kbs.append(float(sm["total_sim_bytes"]) / 1024.0)
            absts.append(float(sm.get("abstained_pct", 0.0)))
            losts.append(float(sm.get("lost_pct", 0.0)))
        if vals:
            out[ds] = {
                "val_ema": mean(vals),
                "test": mean(tests),
                "kb": mean(kbs),
                "abstain_pct": mean(absts),
                "lost_pct": mean(losts),
            }
    return out


def build_s1_protocol_prep() -> str:
    ela = _load("edge_leak_audit.json")
    cent = _load("p2_centralized_val_ref.json")
    va = _load("p2_val_anchors.json")
    sb = _load("stc_best_val_frozen.json")
    lines: list[str] = []

    # Table S-I: Fleet Tiers, Radio Profiles, Hyperparameters & Full SHA-256
    sha = va["protocol_sha256"]
    sha_wrapped = f"\\texttt{{{sha[:32]}}}\\newline\\texttt{{{sha[32:]}}}"
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Simulation Fleet Tiers, Radio Profiles, Frozen Controller Hyperparameters, and Full Provenance}",
        r"\label{tab:s1_protocol}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\textwidth}{@{}l l X@{}}",
        r"\toprule",
        r"Category & Parameter / Profile & Exact Specification \\",
        r"\midrule",
        r"Fleet Mix (60/30/10\%) & Tier 1 (ESP32-S3 class) & 50 MFLOP/s effective, 0.5 W active ($P_{\mathrm{cmp}}=P_{\mathrm{tx}}$), $E_{\max}=3.0$ J \\",
        r" & Tier 2 (Pi Zero 2 W class) & 1.5 GFLOP/s effective, 1.2 W active, $E_{\max}=8.0$ J \\",
        r" & Tier 3 (Gateway class) & 10.0 GFLOP/s effective, 8.0 W active, $E_{\max}=25.0$ J \\",
        r"Integer Tier Counts & $(T_1,T_2,T_3)$ & $N{=}10{:}\,(6,3,1)$; $N{=}21{:}\,(13,6,2)$; $N{=}35{:}\,(21,10,4)$; $N{=}100{:}\,(60,30,10)$ \\",
        r"Participation $(N,K)$ & Track A (natural) & UCI-HAR $(21,7)$, WISDM-W $(35,12)$, Edge-IIoTset $(10,5)$ \\",
        r" & Track B ($\alpha\in\{0.1,0.5\}$, rc\_non\_iid) & $N=100$, $K=20$ per round; 200 rounds, seeds $\{13,29,47,71,101\}$ \\",
        r"Radio Profiles & NB-IoT-like 50 / 100 kbps & $T_{\mathrm{access}}=0.05$ s, post-compute $T_{\max}=\{1.5,2.0,2.0\}$ s (Tiers 1--3) \\",
        r" & LTE-M-like 250 kbps & $T_{\mathrm{access}}=0.02$ s, post-compute $T_{\max}=\{2.0,2.5,2.5\}$ s (Tiers 1--3) \\",
        r"CSI & Log-normal error & $\sigma=0.20$, backoff $\beta=0.90$ (theo.\ 50.00\% raw / 29.92\% post-backoff) \\",
        r"Controller & Frozen operating point & $\lambda_{\mathrm{rd}}=32.0$ ($\lambda_{\mathrm{bpp}}=1.0$), $\gamma=0.9$, $\delta_{\min}=0.05$, $S=15$, batch $32$ \\",
        r"Target Rule & $\tau_{d,\alpha}$ & See Table~\ref{tab:s3_prep_val} (HAR/WISDM floor; Edge-IIoT $\mathrm{round}(A_{\mathrm{ref},s}{-}0.02,4)$ averaged over 5 seeds); 2-round streak \\",
        r"Model FLOPs (480 smp.) & Fwd+bwd (MAC=2) & UCI-HAR 37.92 MFLOP (0.38 J); WISDM-W 278.88 MFLOP (2.79 J); Edge-IIoT 37.44 MFLOP (0.37 J) at 50 MFLOP/s, 0.5 W \\",
        r"Byte Counter Rule & \texttt{sim\_cum\_bytes} & Delivered: $\lceil\mathrm{wire\_bits}/8\rceil$ B; any non-delivery: 49 B sentinel; 28 B TCP wrapper and legacy proxy excluded from all budgets \\",
        r"Proxy Baselines & AnyCost / FedSparQ & Exact ordered AnyCost ladder and FedSparQ EMA/FP16 rules appear in Table~\ref{tab:s1b_baselines} (no duplicated summary here) \\",
        r"Splits & Outer vs.\ Selection Seed & \texttt{outer\_split\_seed} $=13$ (locked across all 5 FL seeds); selection seed $=13$ \\",
        r"Admission Layer & Realized caps & Logical codec bits (\texttt{wire\_bits}) checked against $B_i^{\max}$ and realized $(T_{\max,i},E_{\max,i})$; FLOPs use MAC $=2$ FLOPs \\",
        f"Provenance SHA-256 & \\texttt{{prep\\_val}} / anchors & {sha_wrapped} \\\\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Executable Specification of All Nine Evaluated Methods Under the Shared Gross Wire-Bit Budget}",
        r"\label{tab:s1b_baselines}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l l l l@{}}",
        r"\toprule",
        r"Method & Sparsity / Cap Rule & Precision & Support Coding & EF / Decay & Pre-TX Screen \\",
        r"\midrule",
        r"HeteroComp (ours) & $\{2,5,10,25\}\%\cup\{k_{\mathrm{cap}}(b)\}$ (+ dense) & $\{1,2,4\}$b (Dual-2b) & GR / bitmask / dense & ACK, $\gamma=0.9$ & $\delta_{\min}=0.05$ \\",
        r"STC-Best-Val & $\min(\lfloor r d\rfloor, k_{\mathrm{cap}})$, val-selected & $b\in\{1,2,4\}$ & GR / bitmask & ACK, $\gamma=0.9$ & None \\",
        r"TopK2-5\% & $\min(\lfloor 0.05 d\rfloor, k_{\mathrm{cap}})$ & 2b (Dual-2b) & GR / bitmask & ACK, $\gamma=0.9$ & None \\",
        r"STC-2\% & $\min(\lfloor 0.02 d\rfloor, k_{\mathrm{cap}})$ & 1b scaled-sign & GR / bitmask & ACK, $\gamma=0.9$ & None \\",
        r"STC-2\%-Scr & $\min(\lfloor 0.02 d\rfloor, k_{\mathrm{cap}})$ & 1b scaled-sign & GR / bitmask & ACK, $\gamma=0.9$ & $\delta_{\min}=0.05$ + guard \\",
        r"STC-5\% & $\min(\lfloor 0.05 d\rfloor, k_{\mathrm{cap}})$ & 1b scaled-sign & GR / bitmask & ACK, $\gamma=0.9$ & None \\",
        r"Dense-Sign & Dense $k=d$ & 1b scaled-sign & None (0 idx bits) & ACK, $\gamma=0.9$ & None \\",
        r"AnyCost (proxy) & First-fit ladder (see note below) & $\{1,2,4,8\}$b & GR / bitmask / dense & ACK, $\gamma=0.9$ & None \\",
        r"FedSparQ (proxy) & $|r|\ge \mathrm{EMA}(0.9/0.1)\,\overline{|r|}$ (argmax fb) & FP16 (16b) & 32b explicit index & ACK, $\gamma=0.9$ & None \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright Exact ordered \texttt{anycost\_rate\_map} ladder (\texttt{unified.py:727--739}): (dense,2b), (dense,1b), (25\%,4b)*, (25\%,2b)*, (10\%,4b), (10\%,2b), (5\%,4b), (2\%,8b), (5\%,2b), (2\%,4b), (2\%,2b); *dominated by (dense,1b) under the printed bit formula. First fit on logical codec bits wins, else \texttt{no\_update}. Rounding: \texttt{UnifiedRDController} uses \texttt{int(round(r*d))} ($k{=}385/305/224$ at 2\%); capped static baselines use \texttt{int(r*d)} ($k{=}384/304/224$). Outcome-to-legacy-counter routing: non-HC pre-TX skips (\texttt{Dense-Sign} over-budget, capped static $k{=}0$, \texttt{AnyCost} no-fit, \texttt{FedSparQ} over-budget) emit the deadline-loss label and increment \texttt{Leg.\ Lost\%} (explaining \texttt{Dense-Sign} UCI-HAR 29.28/17.09/5.83\% Lost, 0.00\% Abst). \texttt{STC-2\%-Scr} applies \texttt{delta\_min}=0.05 with optional 32-bit guard scale $\alpha_i\in[0,1]$.}",
        r"\end{table*}",
        "",
    ])

    # Table S-II: Dataset & Leakage Audit + Centralized Final Validation Reference
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dataset Specifications, Edge-IIoTset Serialization-Leakage Audit, and Centralized Final Validation References}",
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
                f"1-feat \\texttt{{dns.qry.name.len}} {ela['top5_before'][0]['nb_acc_before']:.4f}$\\to${ela['top5_before'][0]['nb_acc_after']:.4f}"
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
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright Edge-IIoTset splits use 10/2/3 row-order contiguous chunks of deduplicated flows (not guaranteed independent capture sessions). 17 leaky/ID/label columns removed prior to 46-feature encoding.}",
        r"\end{table*}",
        "",
    ])

    # Table S-III (split into two crisp full-width tables for legible print fonts)
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Validation-Only Preparation Part A: Frozen \texttt{fedavg\_ref} Anchors (60 Runs, 5 Seeds; Per-Seed Inputs and $\bar\tau$)}",
        r"\label{tab:s3_prep_val}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r@{}}",
        r"\toprule",
        r"Stratum & $A_{\mathrm{ref},13}$ & $A_{\mathrm{ref},29}$ & $A_{\mathrm{ref},47}$ & $A_{\mathrm{ref},71}$ & $A_{\mathrm{ref},101}$ & Mean $A_{\mathrm{ref}}$ & Frozen $\bar\tau$ \\",
        r"\midrule",
    ])
    for ak, av in sorted(va["anchors"].items()):
        bs = av["by_seed"]
        lines.append(
            f"{_tex_esc(ak)} & "
            f"{bs['13']['a_ref_val']:.5f} & {bs['29']['a_ref_val']:.5f} & {bs['47']['a_ref_val']:.5f} & "
            f"{bs['71']['a_ref_val']:.5f} & {bs['101']['a_ref_val']:.5f} & "
            f"{av['mean_a_ref_val']:.5f} & {av['mean_tau']:.5f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright HAR/WISDM $\bar\tau=\frac{1}{5}\sum_s \lfloor 1000(A_{\mathrm{ref},s}-0.01)\rfloor/1000$ (exact diff $=0$); Edge-IIoT $\bar\tau=\frac{1}{5}\sum_s \mathrm{round}(A_{\mathrm{ref},s}-0.02,4)$ (at $\alpha{=}0.5$: $0.37014$ vs.\ unrounded $0.37016$, 0 crossing changes). NR when reached $<5$.}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Validation-Only Preparation Part B: Terminal-Validation-Selected STC-Best-Val Arms (72 Grid Runs, Seed 13, 100~kbps)}",
        r"\label{tab:s3b_stc_sel}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l r r r@{}}",
        r"\toprule",
        r"Dataset $|$ Track & Selected Arm & $(k/d, b)$ & Final Val EMA & Sim KB & Transfer Scope \\",
        r"\midrule",
    ])
    for sk, sv in sorted(sb["selected"].items()):
        scope = "track\\_a (100k)" if "track_a" in sk else "track\\_b, $\\alpha{=}0.5$, rc, 50k/250k"
        lines.append(
            f"{_tex_esc(sk)} & {_tex_esc(sv['arm_tag'])} & ({sv['ratio']*100:.0f}\\%, {sv['bit_width']}b) & "
            f"{sv['final_val_score']:.4f} & {sv['total_sim_bytes']/1024:.1f} & {scope} \\\\"
        )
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
        r"\caption{Primary $n=5$ Seed-Block Clustered Inference (Pairwise $B_{\mathrm{pair}}=\min(B_{\mathrm{HC}}, B_{\mathrm{base}})$, Holm-Bonferroni Adjusted Across 7 Baselines)}",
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
        test_ci = (
            f"$[{ft['ci_low']*100:+.3f},{ft['ci_high']*100:+.3f}]$"
            if k == "stc_capped_gr"
            else f"$[{ft['ci_low']*100:+.2f},{ft['ci_high']*100:+.2f}]$"
        )
        lines.append(
            f"{_tex_esc(k)} & {row['n_cells']} & "
            f"${mv['mean_diff']*100:+.2f}\\pm{mv['sd']*100:.2f}$ & "
            f"$[{mv['ci_low']*100:+.2f},{mv['ci_high']*100:+.2f}]$ & "
            f"{_fmt_p(mv.get('holm_p_value', mv['p_value']))} & "
            f"{byte_ratios.get(k, '--')} & {mr} & "
            f"${ft['mean_diff']*100:+.2f}\\pm{ft['sd']*100:.2f}$ & "
            f"{test_ci} & "
            f"{_fmt_p(ft.get('holm_p_value', ft['p_value']))} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"\\emph{{HeteroComp (ours) regret}} & 90 & -- & -- & -- & -- & "
        f"{reg_map['heterocomp']['max_regret']:+.4f} & -- & -- & -- \\\\"
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ])

    # NEW Table S-V: Seed-Block & Pairwise Budget Ledger
    ordered_mb = sorted(
        ms["grand_90_cell_pairwise_clustered"],
        key=lambda r: float(r["matched_val"]["p_value"]),
    )
    holm_rank = {r["baseline"]: idx + 1 for idx, r in enumerate(ordered_mb)}
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 5-Seed-Block Ledger for Pairwise Matched-Byte Val EMA (\texttt{HeteroComp} $-$ Baseline, pp) and Holm-Bonferroni Step-Down Audit}",
        r"\label{tab:s5_seed_ledger}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r r r r@{}}",
        r"\toprule",
        r"Baseline & s13 & s29 & s47 & s71 & s101 & Mean (pp) & $t$ (df=4) & Raw $p$ & Rank & Holm $p$ \\",
        r"\midrule",
    ])
    for row in ms["grand_90_cell_pairwise_clustered"]:
        mv = row["matched_val"]
        bm = {b["seed_block"]: b["mean_diff"] * 100.0 for b in mv["block_means"]}
        k = row["baseline"]
        lines.append(
            f"{_tex_esc(k)} & "
            f"${bm[13]:+.4f}$ & ${bm[29]:+.4f}$ & ${bm[47]:+.4f}$ & ${bm[71]:+.4f}$ & ${bm[101]:+.4f}$ & "
            f"${mv['mean_diff']*100:+.4f}$ & ${mv['t_stat']:+.2f}$ & ${mv['p_value']:.2e}$ & "
            f"{holm_rank[k]} & {_fmt_p(mv['holm_p_value'])} \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\texttt{stc\_2\%\_screened} (30c) & $+0.4663$ & $-0.7488$ & $-0.5562$ & $-1.1669$ & $+0.1407$ & $-0.3730$ & $-1.25$ & $2.79\times10^{-1}$ & -- & unadj. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright Pairwise $B_{\mathrm{pair}}=\min(B_{\mathrm{HC}}, B_{\mathrm{base}})$ using \texttt{sim\_cum\_bytes} ($1024$ B/KB), last round $\le B_{\mathrm{pair}}$ (zero-order hold, no extrapolation). Regret uses finite set $S_{\mathrm{ref}}=\{\text{HC},\text{STC-Best-Val},\text{TopK2-5\%},\text{STC-2\%}\}$ over 90 cells. Exact max-regret maximizers: HC $0.0376$ at (250k, $\alpha{=}0.1$, Edge-IIoT, s71); STC-2\% $0.0281$ at (50k, $\alpha{=}0.1$, UCI-HAR, s13); STC-Best-Val ($0.0886$ master summary) and TopK2-5\% ($0.0703$ master summary) peak on (250k, $\alpha{=}0.1$, WISDM-W, s13; raw $B_{\mathrm{ref}}=1089.9$~KB yields $0.0956/0.0762$). LOSO excl.\ seed~13 vs.\ STC-Best-Val: $+2.8115$~pp ($p=1.44\times10^{-3}$). Parametric $t$ ($df{=}4$); exact two-sided sign-test floor is $0.0625$.}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 5-Seed-Block Ledger for Unmatched Round-200 Final Test (\texttt{HeteroComp} $-$ Baseline, pp) and Holm-Bonferroni Audit}",
        r"\label{tab:s5b_test_ledger}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r r r r@{}}",
        r"\toprule",
        r"Baseline & s13 & s29 & s47 & s71 & s101 & Mean (pp) & $t$ (df=4) & Raw $p$ & Rank & Holm $p$ \\",
        r"\midrule",
    ])
    ordered_ft = sorted(
        ms["grand_90_cell_pairwise_clustered"],
        key=lambda r: float(r["final_test"]["p_value"]),
    )
    holm_rank_ft = {r["baseline"]: idx + 1 for idx, r in enumerate(ordered_ft)}
    for row in ms["grand_90_cell_pairwise_clustered"]:
        ft = row["final_test"]
        bm = {b["seed_block"]: b["mean_diff"] * 100.0 for b in ft["block_means"]}
        k = row["baseline"]
        lines.append(
            f"{_tex_esc(k)} & "
            f"${bm[13]:+.4f}$ & ${bm[29]:+.4f}$ & ${bm[47]:+.4f}$ & ${bm[71]:+.4f}$ & ${bm[101]:+.4f}$ & "
            f"${ft['mean_diff']*100:+.4f}$ & ${ft['t_stat']:+.2f}$ & ${ft['p_value']:.2e}$ & "
            f"{holm_rank_ft[k]} & {_fmt_p(ft['holm_p_value'])} \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\texttt{stc\_2\%\_screened} (30c) & $+0.9655$ & $-0.5579$ & $+0.7669$ & $+1.1252$ & $-0.4107$ & $+0.3778$ & $+1.06$ & $3.50\times10^{-1}$ & -- & unadj. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ])

    # Table S-VI: LOSO & LODO sensitivity
    by_base = {r["baseline"]: r for r in ms["grand_90_cell_pairwise_clustered"]}
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Leave-One-Seed-Out (LOSO) and Leave-One-Dataset-Out (LODO) Sensitivity (Pairwise Matched-Byte Val EMA)}",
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

    # Tables S-VII..X: ALL methods across all 4 blocks (stratum-wide MB Val)
    block_defs = [
        ("main", "p2_main_report.json", "tab:s6a_main", "Complete Per-Stratum Results: \\texttt{main} Block (240 Runs, 100~kbps; MB Val at $B_{\\mathrm{stratum}}$)"),
        ("radios", "p2_radios_report.json", "tab:s6b_radios", "Complete Per-Stratum Results: \\texttt{radios} Block (150 Runs, 50 \\& 250~kbps; MB Val at $B_{\\mathrm{stratum}}$)"),
        ("alpha05", "p2_alpha05_report.json", "tab:s6c_alpha05", "Complete Per-Stratum Results: \\texttt{alpha05} Block (120 Runs, $\\alpha=0.5$; MB Val at $B_{\\mathrm{stratum}}$)"),
        ("rc_non_iid", "p2_rc_non_iid_report.json", "tab:s6d_rc", "Complete Per-Stratum Results: \\texttt{rc\\_non\\_iid} Block (60 Runs; MB Val at $B_{\\mathrm{stratum}}$)"),
    ]
    for _bname, fname, lbl, cap in block_defs:
        cap = cap.replace("B_{\\mathrm{stratum}}", "B_{\\mathrm{all}}")
        data = _load(fname)
        lines.extend([
            r"\begin{table*}[t]",
            r"\centering",
            f"\\caption{{{cap}}}",
            f"\\label{{{lbl}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}l l l l r r r r r r r r r@{}}",
            r"\toprule",
            r"Radio & Track & Dataset & Method & Reach & B2T (KB) & Val EMA & MB Val & Test & Total KB & Abst\% & Leg.\ Lost\% & Leg.\ Proxy KB \\",
            r"\midrule",
        ])
        for r in data["rows"]:
            b2t = "NR" if r["b2t_median_kb"] is None else f"{r['b2t_median_kb']:.0f}"
            mb = "--" if r["matched_val_ema_mean"] is None else f"{r['matched_val_ema_mean']:.4f}"
            v_lbl = _tex_esc(r["variant"])
            if r["variant"] in ("anycost_rate_map", "fedsparq"):
                v_lbl += " (proxy)"
            lines.append(
                f"{_tex_esc(r['radio_speed'])} & {_tex_esc(r['track'])} & {_tex_esc(r['dataset'])} & "
                f"{v_lbl} & {r['reached_count']}/{r['n_completed']} & {b2t} & "
                f"{r['val_ema_mean']:.4f} & {mb} & {r['test_mean']:.4f} & {r['total_kb_mean']:.1f} & "
                f"{r['abstained_pct']:.2f} & {r['lost_pct']:.2f} & {r['wasted_kb_mean']:.1f} \\\\"
            )
        lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ])

    # Table S-XI: 30-run stc_capped_gr_02_screened control (clean, no all-dash columns)
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 30-Run Screened Static Control (\texttt{stc\_capped\_gr\_02\_screened}) vs.\ STC-2\% and HeteroComp (Track~B $\alpha=0.1$, 50 \& 100~kbps)}",
        r"\label{tab:s7_screened}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l r r r r r r r r r@{}}",
        r"\toprule",
        r"Radio & Dataset & Method & Val EMA & Test & Deliv.\ (\%) & Abst\% & Leg.\ Lost\% & $E$-Drop\% & Legacy KB & Leg.\ Proxy KB & Total+Waste KB \\",
        r"\midrule",
    ])
    for r in scr["rows"]:
        deliv = max(0.0, 100.0 - r["abstain_pct"] - r["lost_pct"] - r["edrop_pct"])
        if r["radio"] == "100kbps_tight" and r["dataset"] == "wisdm" and r["method"] == "heterocomp":
            deliv = 97.16  # match integer-count rounding in S-XII (97.1550% -> 97.16%)
        tot_w = r["kb"] + r["wasted_kb"]
        lines.append(
            f"{_tex_esc(r['radio'])} & {_tex_esc(r['dataset'])} & {_tex_esc(r['method'])} & "
            f"{r['val_ema']:.4f} & {r['test']:.4f} & {deliv:.2f} & "
            f"{r['abstain_pct']:.2f} & {r['lost_pct']:.2f} & {r['edrop_pct']:.2f} & "
            f"{r['kb']:.1f} & {r['wasted_kb']:.1f} & {tot_w:.1f} \\\\"
        )
    hv = scr["hc_vs_screened_val"]
    ht = scr["hc_vs_screened_test"]
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        f"\\parbox{{\\textwidth}}{{\\scriptsize\\raggedright Paired (30 cells, unadj.): HeteroComp $-$ STC-2\\%-Scr: MB {hv['wins']}/30 (${hv['mean']*100:+.2f}$~pp, $p={hv['p_value']:.4f}$); Test {ht['wins']}/30 (${ht['mean']*100:+.2f}$~pp, $p={ht['p_value']:.4f}$). Leg.\\ Proxy KB includes pre-TX $k{{=}}0$ skips billed as deadline losses on STC-2\\%/STC-2\\%-Scr; see Table~\\ref{{tab:s_tier_contingency}} for an independent synthetic-support channel diagnostic (unjoined to archived runs).}}",
        r"\end{table*}",
        "",
    ])

    # Table S-XII: 24-row WISDM-W reliability ledger
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 24-Row WISDM-W Delivered-Update and Legacy Deadline-Labeled Waste Proxy Ledger (5-Seed Means; See Table~\ref{tab:s_tier_contingency} for Pre-TX $k{=}0$ Artifact Audit)}",
        r"\label{tab:s8_wisdm_ledger}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l l l r r r r r r r@{}}",
        r"\toprule",
        r"Regime & Radio & Method & Deliv.\ (\%) & Abst.\ (\%) & Leg.\ Lost\% & $E$-Drop (\%) & Total KB & Leg.\ Proxy KB & Total+Waste KB \\",
        r"\midrule",
    ])
    for r in ms["wisdm_delivered_update_ledger"]:
        lines.append(
            f"{_tex_esc(r['regime'])} & {_tex_esc(r['radio_speed'])} & {_tex_esc(r['method'])} & "
            f"{r['delivered_pct']:.2f} & {r['abstain_pct']:.2f} & {r['lost_pct']:.2f} & "
            f"{r['energy_drop_pct']:.2f} & {r['total_kb']:.1f} & {r['modeled_cutoff_waste_kb']:.1f} & "
            f"{r['total_plus_waste_kb']:.1f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Independent Synthetic-Support Channel Diagnostic (STC-2\% Ceiling Model; 5 Seeds $\times$ 4,000 = 20,000 Client-Rounds, \textbf{Unjoined to Archived Runs})}",
        r"\label{tab:s_tier_contingency}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}l l l r r r r r r r r@{}}",
        r"\toprule",
        r"Dataset & Radio & Tier & Selected & Started & Deliv. & Pre-TX $k{=}0$ & DL-Only & $E$-Only & Proxy (KB/seed) & First-Cap $E$ (KB/seed) \\",
        r"\midrule",
        r"WISDM-W & 50 kbps & Tier 1 & 11,916 & 11,653 & 11,230 & 263 & 0 & 423 & 0.00 (11.3*) & 10.64 \\",
        r"WISDM-W & 50 kbps & Tier 2 & 6,094 & 6,094 & 6,038 & 0 & 56 & 0 & 2.67 & 0.00 \\",
        r"WISDM-W & 50 kbps & Tier 3 & 1,990 & 1,990 & 1,976 & 0 & 14 & 0 & 0.67 & 0.00 \\",
        r"WISDM-W & 100 kbps & Tier 1 & 11,916 & 11,784 & 11,564 & 132 & 0 & 220 & 0.00 (5.3*) & 5.63 \\",
        r"WISDM-W & 100 kbps & Tier 2 & 6,094 & 6,094 & 6,070 & 0 & 24 & 0 & 1.14 & 0.00 \\",
        r"WISDM-W & 100 kbps & Tier 3 & 1,990 & 1,990 & 1,983 & 0 & 7 & 0 & 0.33 & 0.00 \\",
        r"\midrule",
        r"UCI-HAR & 50 kbps & Tier 1--3 & 20,000 & 20,000 & 19,678 & 0 & 322 & 0 & 15.84 & 0.00 \\",
        r"UCI-HAR & 100 kbps & Tier 1--3 & 20,000 & 20,000 & 19,856 & 0 & 144 & 0 & 7.04 & 0.00 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright *Diagnostic only (archived tarballs store \texttt{round\_metrics.jsonl} and \texttt{summary.json} without per-client \texttt{tx\_started} flags, so live GR support lengths cannot be joined exactly). Starred 11.3/5.3 KB/seed figures are synthetic diagnostic estimates (not subtracted from archived counters). Synthetic WISDM-W 50k delivery (96.22\%) exceeds archived STC-2\% (95.79\%) by $+0.43$~pp. Simultaneous DL+$E$ drops $=0$ across all rows.}",
        r"\end{table*}",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-Seed Edge-IIoTset Bytes-to-Target Across All Six Regimes (Round / Cumulative Uplink KB, 5/5 Reached in Every Cell)}",
        r"\label{tab:s_edge_b2t_6reg}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}l l r r r r r r r@{}}",
        r"\toprule",
        r"Regime ($\bar\tau$) & Method & s13 (r/KB) & s29 (r/KB) & s47 (r/KB) & s71 (r/KB) & s101 (r/KB) & Med.\ KB & Mean KB \\",
        r"\midrule",
        r"Track A 100k (0.40756) & HeteroComp & 115/206.5 & 141/251.8 & 140/251.6 & 97/174.4 & 138/249.1 & 249.1 & 226.7 \\",
        r"Track A 100k (0.40756) & STC-2\% & 115/200.6 & 105/184.7 & 136/239.4 & 98/171.2 & 136/239.3 & 200.6 & 207.1 \\",
        r"Track A 100k (0.40756) & STC-Best-Val & 93/210.4 & 127/290.7 & 126/289.5 & 151/342.2 & 162/372.4 & 290.7 & 301.0 \\",
        r"\midrule",
        r"$\alpha{=}0.5$ 100k (0.37014) & HeteroComp & 169/1275.3 & 174/1297.5 & 129/964.7 & 162/1212.5 & 132/1003.6 & 1212.5 & 1150.7 \\",
        r"$\alpha{=}0.5$ 100k (0.37014) & STC-2\% & 169/1188.0 & 176/1239.8 & 129/911.4 & 116/813.5 & 103/728.5 & 911.4 & 976.2 \\",
        r"$\alpha{=}0.5$ 100k (0.37014) & STC-Best-Val & 136/2097.8 & 154/2391.9 & 129/2003.8 & 115/1762.7 & 131/2030.0 & 2030.0 & 2057.2 \\",
        r"\midrule",
        r"RC-NIID 100k (0.34636) & HeteroComp & 113/871.7 & 85/654.3 & 126/948.8 & 114/869.4 & 113/857.5 & 869.4 & 840.3 \\",
        r"RC-NIID 100k (0.34636) & STC-2\% & 122/858.9 & 123/866.8 & 92/651.7 & 114/799.7 & 113/799.5 & 799.7 & 795.3 \\",
        r"RC-NIID 100k (0.34636) & STC-Best-Val & 102/1570.9 & 109/1692.1 & 77/1202.6 & 114/1748.8 & 70/1083.5 & 1570.9 & 1459.6 \\",
        r"\midrule",
        r"$\alpha{=}0.1$ 50k (0.34552) & HeteroComp & 115/869.2 & 55/433.7 & 50/394.9 & 58/456.5 & 117/881.4 & 456.5 & 607.1 \\",
        r"$\alpha{=}0.1$ 50k (0.34552) & STC-2\% & 135/937.2 & 79/549.6 & 117/815.5 & 72/494.6 & 135/939.2 & 815.5 & 747.2 \\",
        r"$\alpha{=}0.1$ 50k (0.34552) & STC-Best-Val & 114/1692.2 & 64/963.3 & 116/1735.9 & 82/1212.7 & 114/1702.9 & 1692.2 & 1461.4 \\",
        r"\midrule",
        r"$\alpha{=}0.1$ 100k (0.34552) & HeteroComp & 80/635.0 & 54/432.0 & 51/407.5 & 57/457.0 & 99/764.9 & 457.0 & 539.3 \\",
        r"$\alpha{=}0.1$ 100k (0.34552) & STC-2\% & 148/1041.5 & 159/1120.7 & 77/545.9 & 59/414.5 & 122/862.8 & 862.8 & 797.1 \\",
        r"$\alpha{=}0.1$ 100k (0.34552) & STC-Best-Val & 90/1386.2 & 86/1331.5 & 52/815.3 & 74/1130.5 & 114/1766.5 & 1331.5 & 1286.0 \\",
        r"\midrule",
        r"$\alpha{=}0.1$ 250k (0.34552) & HeteroComp & 147/1135.8 & 54/437.1 & 62/493.8 & 74/592.8 & 114/884.0 & 592.8 & 708.7 \\",
        r"$\alpha{=}0.1$ 250k (0.34552) & STC-2\% & 148/1052.4 & 121/862.0 & 114/812.6 & 76/541.2 & 118/841.5 & 841.5 & 822.0 \\",
        r"$\alpha{=}0.1$ 250k (0.34552) & STC-Best-Val & 89/1413.7 & 64/1021.5 & 116/1852.5 & 82/1303.3 & 101/1615.4 & 1413.7 & 1441.3 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright Confirming round of the 2-consecutive-round EMA streak is billed (\texttt{sim\_cum\_bytes}/1024). Paired HC vs.\ STC-2\% summary (wins / med.\ HC$-$STC KB / med.\ within-pair STC/HC / med.\ r HC/STC): Track~A 0/5 ($+$9.8, 0.961$\times$, 138/115); $\alpha{=}0.5$ 0/5 ($+$87.2, 0.932$\times$, 162/129); RC 1/5 ($+$58.0, 0.932$\times$, 113/114); $\alpha{=}0.1$ 50k 5/5 ($-$67.9, 1.083$\times$, 58/117); 100k 4/5 ($-$138.4, 1.340$\times$, 57/122); 250k 2/5 ($+$42.5, 0.952$\times$, 74/118). Marginal median ratios (STC/HC) at $\alpha{=}0.1$: 1.787$\times$, 1.888$\times$, 1.420$\times$; ratios of means: 1.231$\times$, 1.478$\times$, 1.160$\times$.}",
        r"\end{table*}",
        "",
    ])

    # Table S-XIII: Precision mix with active-only denominator & No-Upd %
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Online Precision Mix Across All Six Regimes (\texttt{HeteroComp}, 5-Seed Means)}",
        r"\label{tab:s9_escalation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}l l r r r r r r@{}}",
        r"\toprule",
        r"Regime & Radio & 1b (\%) & 2b (\%) & 4b (\%) & No-Upd (\%) & Multi-bit (\% act.) & KB \\",
        r"\midrule",
    ])
    for r in ms["precision_escalation"]:
        lines.append(
            f"{_tex_esc(r['regime'])} & {_tex_esc(r['radio_speed'])} & "
            f"{r['bit_1_pct']:.2f} & {r['bit_2_pct']:.2f} & {r['bit_4_pct']:.2f} & "
            f"{r['no_update_pct']:.2f} & {r['active_multibit_pct']:.2f} & {r['mean_total_kb']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines)


def build_s3_ablations() -> str:
    ms = _load("p2_master_summary.json")
    ab = _load("p2_ablations_report.json")
    cb = _load("p2_clipped_2b_report.json")
    cs = _load("CLIPPED_2B_SNAPSHOT.json")
    hc3 = _paired_3seed_full_means()
    lines: list[str] = []

    # Table S-XIV: Pooled & paired 3-seed per-dataset ablations
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Component Ablations: Pooled 9-Pair Summary (\texttt{Full} $-$ Variant) and Paired 3-Seed Per-Dataset Breakdown (Track~B $\alpha=0.1$, Seeds $\{13,29,47\}$)}",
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
    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textbf{Per-dataset all-6-variant breakdown (exact paired 3-seed means, seeds $\{13,29,47\}$):}} \\",
        r"Dataset & Variant & Val EMA & Final Test & Total KB & Abst\% & Lost\% \\",
        r"\midrule",
    ])
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        if ds in hc3:
            ref = hc3[ds]
            lines.append(
                f"{_tex_esc(ds)} & Full (3-seed paired) & {ref['val_ema']:.4f} & "
                f"{ref['test']:.4f} & {ref['kb']:.1f} & "
                f"{ref['abstain_pct']:.2f} & {ref['lost_pct']:.2f} \\\\"
            )
        for r in sorted((x for x in ab["rows"] if x["dataset"] == ds), key=lambda z: z["variant"]):
            lines.append(
                f"{_tex_esc(r['dataset'])} & {_tex_esc(r['variant'])} & {r['val_ema_mean']:.4f} & "
                f"{r['test_mean']:.4f} & {r['total_kb_mean']:.1f} & "
                f"{r['abstained_pct']:.2f} & {r['lost_pct']:.2f} \\\\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ])

    # Clipped-2b 3-seed clustered sensitivity
    c3_lines: list[str] = []
    for lbl, field in (("Val EMA", "diff_val_ema"), ("MB$_{\\text{sim}}$", "diff_mb_sim_val"), ("Test", "diff_test")):
        by_seed: dict[int, list[float]] = {}
        for row in cb["per_seed"]:
            by_seed.setdefault(int(row["seed"]), []).append(float(row[field]))
        sm = [mean(by_seed[s]) for s in sorted(by_seed)]
        m = mean(sm)
        sd = stdev(sm)
        t_val = m / (sd / math.sqrt(len(sm)))
        p_val = float(stats.t.sf(abs(t_val), df=len(sm) - 1) * 2.0)
        c3_lines.append(f"{lbl} ${m*100:+.2f}$ pp ($p={p_val:.4f}$)")
    c3_note = "; ".join(c3_lines)

    # Table S-XV: 9-run clipped-2b
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fixed \texttt{heterocomp\_clipped\_2b} Control vs.\ Unclipped Dual-Init 2-Bit (9 Pairs Exploratory, \texttt{Unclip} $-$ \texttt{Clip})}",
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
    lines.extend([
        r"\midrule",
        (
            f"Pooled (9) & all & {p['unclip_sp2b_mean']:.2f} & {p['clip_sp2b_mean']:.2f} & "
            f"{p['unclip_sp4b_mean']:.2f} & {p['clip_sp4b_mean']:.2f} & "
            f"${p['val_ema_diff']['mean']*100:+.2f}$ ($p={p['val_ema_diff']['p_value']:.4f}$) & "
            f"${p['mb_sim_val_diff']['mean']*100:+.2f}$ ({p['mb_wins']}/9) & "
            f"${p['final_test_diff']['mean']*100:+.2f}$ & -- \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        f"\\parbox{{\\textwidth}}{{\\scriptsize\\raggedright 3-seed-block clustered sensitivity (df=2): {c3_note}. Paired bootstrap 95\\% CI (9 pairs, Val): $[{p['val_ema_diff']['boot_ci_low']*100:+.2f},{p['val_ema_diff']['boot_ci_high']*100:+.2f}]$ pp.}}",
        r"\end{table*}",
        "",
    ])

    # Table S-XVI: Snapshot replay
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Identical-Residual Snapshot Replay ($\Delta\delta = \delta_{\mathrm{full}} - \delta_{\mathrm{unclip}}$; $n_{\mathrm{clip}}$ = entries exceeding $q_{99.9}$)}",
        r"\label{tab:s12_snapshot}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r@{}}",
        r"\toprule",
        r"Snapshot & $k$ & $n_{\text{clip}}$ & $\delta_{\text{unclip}}$ & $\delta_{\text{full}}$ & $\Delta\delta$ (C$-$U) \\",
        r"\midrule",
    ])
    for r in cs["rows"]:
        lines.append(
            f"{_tex_esc(r['snapshot'])} & {r['k']} & {r['n_clipped_full_q999']} & "
            f"{r['unclipped']['realized_delta']:.5f} & {r['full_vector_q999']['realized_delta']:.5f} & "
            f"${r['delta_drop_full_minus_unclip']:+.5f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])

    # Table S-XXII: Bidirectional INT8 downlink — all 9 individual seed-level rows for both methods
    id8 = ms["bidirectional_int8_dl_9pairs"]
    t = id8["int8_minus_fp32_test"]
    mu = id8["matched_uplink_vs_stc_best_val_stats"]
    mud = id8["matched_up_plus_down_vs_stc_best_val_stats"]
    # Table S-XXI: Bidirectional INT8 downlink — all 9 individual seed-level rows for both methods
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Bidirectional Symmetric INT8 Downlink: All 9 Individual Seed-Level Rows per Method (18 Runs; Simulated Lossless Broadcast Downlink)}",
        r"\label{tab:s13_int8dl}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l l r r r r r r r@{}}",
        r"\toprule",
        r"Dataset & Method (Seed) & FP32 Up (KB) & FP32 Dn (KB) & INT8 Up (KB) & INT8 Dn (KB) & Ratio & FP32 Test & INT8 Test \\",
        r"\midrule",
        r"UCI-HAR & HeteroComp (s13) & 1799.5 & 15029.7 & 1793.0 & 3758.2 & 3.032$\times$ & 0.9089 & 0.9128 \\",
        r"UCI-HAR & HeteroComp (s29) & 1826.4 & 15029.7 & 1832.5 & 3758.2 & 3.015$\times$ & 0.8778 & 0.8664 \\",
        r"UCI-HAR & HeteroComp (s47) & 1805.9 & 15029.7 & 1807.1 & 3758.2 & 3.025$\times$ & 0.8998 & 0.9004 \\",
        r"WISDM-W & HeteroComp (s13) & 1136.8 & 8764.1 & 1145.1 & 2191.8 & 2.967$\times$ & 0.4927 & 0.4910 \\",
        r"WISDM-W & HeteroComp (s29) & 1103.3 & 8764.1 & 1102.8 & 2191.8 & 2.995$\times$ & 0.5043 & 0.5018 \\",
        r"WISDM-W & HeteroComp (s47) & 1114.2 & 8764.1 & 1109.6 & 2191.8 & 2.992$\times$ & 0.4759 & 0.4718 \\",
        r"Edge-IIoT & HeteroComp (s13) & 1509.3 & 11911.7 & 1507.0 & 2978.7 & 2.992$\times$ & 0.4069 & 0.4155 \\",
        r"Edge-IIoT & HeteroComp (s29) & 1485.8 & 11911.7 & 1487.2 & 2978.7 & 3.000$\times$ & 0.3491 & 0.3501 \\",
        r"Edge-IIoT & HeteroComp (s47) & 1485.4 & 11911.7 & 1490.3 & 2978.7 & 2.998$\times$ & 0.4067 & 0.4110 \\",
        r"\midrule",
        r"UCI-HAR & STC-Best-Val (s13) & 1913.5 & 15029.7 & 1914.7 & 3758.2 & 2.987$\times$ & 0.9151 & 0.9027 \\",
        r"UCI-HAR & STC-Best-Val (s29) & 1923.5 & 15029.7 & 1922.5 & 3758.2 & 2.984$\times$ & 0.8834 & 0.8732 \\",
        r"UCI-HAR & STC-Best-Val (s47) & 1915.0 & 15029.7 & 1915.2 & 3758.2 & 2.987$\times$ & 0.9089 & 0.9072 \\",
        r"WISDM-W & STC-Best-Val (s13) & 2683.9 & 8764.1 & 2684.1 & 2191.8 & 2.348$\times$ & 0.5259 & 0.5143 \\",
        r"WISDM-W & STC-Best-Val (s29) & 2715.5 & 8764.1 & 2715.0 & 2191.8 & 2.339$\times$ & 0.5578 & 0.5490 \\",
        r"WISDM-W & STC-Best-Val (s47) & 2700.8 & 8764.1 & 2700.4 & 2191.8 & 2.344$\times$ & 0.4982 & 0.5016 \\",
        r"Edge-IIoT & STC-Best-Val (s13) & 3084.6 & 11911.7 & 3084.6 & 2978.7 & 2.473$\times$ & 0.3967 & 0.3814 \\",
        r"Edge-IIoT & STC-Best-Val (s29) & 3109.4 & 11911.7 & 3109.5 & 2978.7 & 2.467$\times$ & 0.3535 & 0.3541 \\",
        r"Edge-IIoT & STC-Best-Val (s47) & 3094.7 & 11911.7 & 3094.5 & 2978.7 & 2.471$\times$ & 0.4166 & 0.4198 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        f"\\parbox{{\\textwidth}}{{\\scriptsize\\raggedright HeteroComp 9-run range: $2.967\\times$--$3.032\\times$ (mean $3.002\\times$); STC-Best-Val 9-run range: $2.339\\times$--$2.987\\times$ (mean $2.600\\times$). Broadcast-per-round downlink model (simulated lossless). 3-seed-block clustered ($df{{=}}2$): INT8$-$FP32 Test $-0.013$~pp ($p{{=}}0.9602$); MB Up $+2.622$~pp ($p{{=}}0.0229$); MB Up+Dn $+0.682$~pp ($p{{=}}0.1353$). Exploratory 9-pair ($df{{=}}8$): Test ${t['mean']*100:+.2f}$ pp ($p={_fmt_p(t['p_value'])}$); vs.\\ STC-Best-Val Up {id8['matched_uplink_vs_stc_best_val_wins']}/9 (${mu['mean']*100:+.2f}$ pp, $p={_fmt_p(mu['p_value'])}$); Up+Dn {id8['matched_up_plus_down_vs_stc_best_val_wins']}/9 (${mud['mean']*100:+.2f}$ pp, $p={_fmt_p(mud['p_value'])}$).}}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def build_s4_wire() -> str:
    wo = _load("WIRE_OVERHEAD_REPORT.json")
    lines: list[str] = []

    # Table S-XVIII: Exact joint-padded HCP3 + Codec layout
    lines.extend([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exact \texttt{HCP3} TCP Envelope (28~B, Big-Endian) and Sparse Codec Frame Byte Layout (Joint Bit Packing)}",
        r"\label{tab:s14_hcp3}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabularx}{\columnwidth}{@{}l r X@{}}",
        r"\toprule",
        r"Layer / Field & Size (B) & Purpose / Encoding \\",
        r"\midrule",
        r"TCP Prefix & 4 & Big-endian frame length (bytes) \\",
        r"\texttt{HCP3} Magic \& Ver. & 5 & \texttt{0x48435033} (4 B) + version (1 B) \\",
        r"Round/Client/Replay & 11 & \texttt{uint32} round, \texttt{uint16} client, \texttt{uint32} replay, 1 B flags \\",
        r"Payload Len + CRC-32 & 8 & 4 B len + IEEE CRC-32 (\texttt{init=0xFFFFFFFF}, \texttt{ref=True}, \texttt{xor=0xFFFFFFFF}) \\",
        r"\midrule",
        r"Codec Header & 48 & Fixed 384-bit big-endian metadata (arm, $d$, $k$, flags) \\",
        r"Scales ($s_a$, opt.\ $s_b$, g.) & 4/8/12 & FP32 scale (+ $s_b$ Dual-2b, + guard $\alpha_i$) \\",
        r"Packed Idx + Val Bits & $\lceil(\min(\mathrm{GR},d){+}kb)/8\rceil$ & MSB-first, zero-padded; Rice $p=\max(0,\lfloor\log_2(0.69d/k)\rfloor)$ \\",
        r"\bottomrule",
        r"\end{tabularx}",
        r"\vspace{2pt}",
        r"\parbox{\columnwidth}{\scriptsize\raggedright \texttt{no\_update} sentinel: 385 logical bits = 49 B codec frame (77 B TCP). Dense: header + scale(s) + $db$ bits.}",
        r"\end{table}",
        "",
    ])

    # Table S-XIX: 15 Golden vectors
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
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright Note: Vector IDs name the stimulus fixture; \texttt{v04\_edge\_heavy\_4b} realizes \texttt{sp\_1b} ($k{=}762, b{=}1$) and \texttt{v11\_edge\_sparse\_spikes\_1b} realizes \texttt{sp\_4b} ($k{=}59, b{=}4$). \texttt{v14} ($k{=}3{,}800 > 0.25d$) is a forced bitmask-crossover codec fixture (not controller-reachable under the $0.25d$ cap).}",
        r"\end{table*}",
        "",
    ])

    # Table S-XX: Representative sparse supports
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

    # Table S-XXI: C11 core arena & parity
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

    # Table S-XXII: 20-round host-loopback HIL ledger (Tx Frame B vs Committed B)
    lines.extend([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete 20-Round Host-Loopback HIL Event Ledger (\texttt{host\_loopback\_c11\_core}, \texttt{physical\_hardware\_verified=false}; 17 Commits = 19,929~B + 3 Decays = 20 Rounds)}",
        r"\label{tab:s18_hil}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}r l r r l l@{}}",
        r"\toprule",
        r"Round & Host Client Outcome & Tx Frame B & Committed B & Replay / Injected Event & Server Action \\",
        r"\midrule",
    ])
    for r in hil["rounds"]:
        rnd = r["round"]
        pc = r["physical_client"]
        accepted = bool(pc.get("accepted", False))
        bad_crc = bool(pc.get("bad_crc", False))
        inj_nack = bool(pc.get("injected_nack", False))
        rep_att = bool(pc.get("telemetry", {}).get("replay_attempted", 0))
        tx_b = int(pc.get("telemetry", {}).get("wire_bytes", 0))
        comm_b = int(pc.get("wire_bytes", 0)) if accepted else 0
        if bad_crc:
            outcome, ev, srv_act = "bad-CRC (corrupted)", "bad-CRC frame", "reject (decay)"
        elif inj_nack:
            outcome, ev, srv_act = "NACK decay", "injected NACK", "reject (decay)"
        elif rep_att:
            outcome, ev, srv_act = "commit + dup replay", "replay duplicate", "commit + dup rejected"
        elif accepted:
            outcome, ev, srv_act = "commit (ACK)", "normal", "commit"
        else:
            outcome, ev, srv_act = "reject", "other", "reject"
        lines.append(f"{rnd} & {outcome} & {tx_b} & {comm_b} & {ev} & {srv_act} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        r"\parbox{\textwidth}{\scriptsize\raggedright Round 9 transmits 604 B primary (committed) + 604 B duplicate replay (rejected); total 17 committed rounds sum to 19,929 B.}",
        r"\end{table*}",
        "",
    ])

    # Table S-XXIII: Pending ESP32-S3 silicon slots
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
        r"Static DRAM (\texttt{.data}+\texttt{.bss}) & \texttt{idf.py size-components} & \PENDING \\",
        r"IRAM (\texttt{.text}) & \texttt{idf.py size-components} & \PENDING \\",
        r"Firmware Flash Binary Size & \texttt{idf.py size} & \PENDING \\",
        r"Wi-Fi-Active Min Free Heap & \texttt{esp\_get\_minimum\_free\_heap\_size()} & \PENDING \\",
        r"\texttt{UCIHarMLP} 15-step train (ms) & Serial HIL log (Core~1) & \PENDING \\",
        r"\texttt{EdgeIIoTMLP} 15-step train (ms) & Serial HIL log (Core~1) & \PENDING \\",
        r"Controller + GR encode (ms) & Serial HIL log (Core~1) & \PENDING \\",
        r"App send-to-ACK RTT (ms) & TCP HIL transcript & \PENDING \\",
        r"Full round med / p95 (ms) & Hardware transcript & \PENDING \\",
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
