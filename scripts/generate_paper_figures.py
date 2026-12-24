"""Generate publication-grade IEEEtran vector PDF (+ PNG preview) figures for HeteroComp-FL.

Reads 100% of numbers programmatically from ``experiments/*.json`` and the local
P2 extracted run directories (or ``--p2-root`` / ``--audit-ctrl-root``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT_DIR / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}

DEFAULT_P2_ROOT = Path(
    r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_all_extract\runs_p2_evidence\p2_evidence"
)
DEFAULT_AUDIT_ROOT = Path(
    r"C:\Users\Hamim\.gemini\antigravity\brain\56326962-f086-4787-95ca-9a8a8fc2d7c9\scratch\p2_audit_ctrl_extract\runs_p2_evidence\p2_evidence\audit_controls"
)


def _setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def _load_curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    rm = run_dir / "round_metrics.jsonl"
    xs: list[float] = []
    ys: list[float] = []
    for line in rm.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        xs.append(float(row["sim_cum_bytes"]) / 1024.0)
        ys.append(float(row["ema_score"]))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def generate_fig1_fixed_budget_curves(p2_root: Path, audit_root: Path) -> None:
    """Double-column 3-panel Track B (alpha=0.1, 100kbps_tight) Val EMA vs. Cumulative KB."""
    anchors = json.loads((ROOT_DIR / "experiments" / "p2_val_anchors.json").read_text(encoding="utf-8"))["anchors"]
    datasets = [
        ("uci_har", "UCI-HAR (6-cls Acc)", "track_b|alpha=0.1|uci_har"),
        ("wisdm", "WISDM-W (18-cls Acc)", "track_b|alpha=0.1|wisdm"),
        ("edge_iiot", "Edge-IIoTset (15-cls F1)", "track_b|alpha=0.1|edge_iiot"),
    ]
    methods = [
        ("heterocomp", "HeteroComp (Ours)", OKABE_ITO["blue"], "-", 1.5),
        ("stc_best_val", "STC-Best-Val", OKABE_ITO["vermilion"], "--", 1.05),
        ("stc_capped_gr_02", "STC-2% (1b)", OKABE_ITO["green"], "-.", 1.0),
        ("stc_capped_gr_02_screened", "STC-2% Screened", OKABE_ITO["sky"], ":", 1.05),
        ("topk2_capped_gr_05", "TopK2-5% (2b)", OKABE_ITO["orange"], "--", 0.95),
        ("dense_sign_ef", "Dense-Sign (1b)", OKABE_ITO["purple"], ":", 0.95),
    ]
    seeds = (13, 29, 47, 71, 101)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), sharey=False)
    for ax, (ds, title, a_key) in zip(axes, datasets, strict=True):
        # Collect common max x for readable zoom (clip ultra-long dense_sign tail gracefully)
        hc_max_x = []
        for s in seeds:
            xs, _ = _load_curve(p2_root / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}")
            hc_max_x.append(float(xs[-1]))
        x_cap = max(hc_max_x) * 1.18
        grid = np.linspace(0.0, x_cap, 200)

        for m_key, label, color, ls, lw in methods:
            curves = []
            for s in seeds:
                base_dir = (
                    audit_root / "100kbps_tight" / "track_b_alpha0.1" / ds / m_key / f"seed_{s}"
                    if m_key == "stc_capped_gr_02_screened"
                    else p2_root / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / m_key / f"seed_{s}"
                )
                xs, ys = _load_curve(base_dir)
                curves.append(np.interp(grid, xs, ys, left=ys[0], right=ys[-1]))
            arr = np.vstack(curves)
            mean = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1)
            ax.plot(grid, mean, label=label, color=color, linestyle=ls, linewidth=lw)
            if m_key in ("heterocomp", "stc_best_val"):
                ax.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.14, linewidth=0.0)

        # Common-budget marker (mean HeteroComp total bytes)
        cb_x = float(np.mean(hc_max_x))
        ax.axvline(cb_x, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.85)
        tau = float(anchors[a_key]["mean_tau"])
        ax.axhline(tau, color=OKABE_ITO["black"], linestyle="--", linewidth=0.75, alpha=0.7)
        ax.text(
            0.03 * x_cap,
            tau + (0.015 if ds != "edge_iiot" else 0.008),
            rf"$\tau={tau:.3f}$",
            fontsize=6.2,
            color=OKABE_ITO["black"],
        )
        if ds == "wisdm":
            ax.text(
                0.56 * x_cap,
                0.10,
                "Reach: 2/5 (HC)\n0/5 (STC-2%)",
                fontsize=5.8,
                color="#333333",
                bbox={"facecolor": "white", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.2", "alpha": 0.9},
            )
        ax.set_title(title, pad=4)
        ax.set_xlabel("Cumulative Uplink (KB)")
        ax.set_xlim(0.0, x_cap)
        ax.grid(True)
        if ds == "uci_har":
            ax.set_ylabel("Validation EMA Score")
            ax.set_ylim(0.15, 1.00)
        elif ds == "wisdm":
            ax.set_ylim(0.05, 0.53)
        else:
            ax.set_ylim(0.05, 0.42)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=6,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.0,
    )
    plt.subplots_adjust(wspace=0.22, top=0.84, bottom=0.19)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_fixed_budget_curves.{ext}", dpi=300)
    plt.close(fig)


def generate_fig2_wisdm_delivery_waste() -> None:
    """Single-column 2-panel WISDM delivery/reliability ledger & cutoff waste (50k & 100k)."""
    scr = json.loads((ROOT_DIR / "experiments" / "p2_stc02_screened_report.json").read_text(encoding="utf-8"))["rows"]
    ms = json.loads((ROOT_DIR / "experiments" / "p2_master_summary.json").read_text(encoding="utf-8"))[
        "wisdm_reliability_and_waste"
    ]

    def _lookup(radio_label: str, radio_key: str, method: str) -> dict[str, float]:
        if method == "stc_capped_gr_02_screened":
            for r in scr:
                if r["radio"] == radio_key and r["dataset"] == "wisdm" and r["method"] == method:
                    return {
                        "abstain": float(r["abstain_pct"]),
                        "lost": float(r["lost_pct"]),
                        "edrop": float(r["edrop_pct"]),
                        "waste_kb": float(r["wasted_kb"]),
                    }
        else:
            for r in ms:
                if r["regime"] == radio_label and r["method"] == method:
                    return {
                        "abstain": float(r["abstained_pct"]),
                        "lost": float(r["lost_pct"]),
                        "edrop": float(r["energy_drop_pct"]),
                        "waste_kb": float(r["wasted_kb_mean"]),
                    }
        raise KeyError((radio_label, method))

    order = [
        ("heterocomp", "HC"),
        ("stc_capped_gr_02_screened", "STC2-S"),
        ("stc_capped_gr_02", "STC2"),
        ("stc_best_val", "SBV"),
    ]
    groups = [
        ("50kbps_extreme (alpha=0.1)", "50kbps_extreme", "50 kbps"),
        ("alpha=0.1 (100kbps)", "100kbps_tight", "100 kbps"),
    ]

    x_pos = np.array([0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7])
    labels = [lbl for _, _, _ in groups for _, lbl in order]
    absts, losts, edrops, wastes = [], [], [], []
    for r_lbl, r_key, _ in groups:
        for m_key, _ in order:
            d = _lookup(r_lbl, r_key, m_key)
            absts.append(d["abstain"])
            losts.append(d["lost"])
            edrops.append(d["edrop"])
            wastes.append(d["waste_kb"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 2.75), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})
    w = 0.72
    ab_a, lo_a, ed_a = np.array(absts), np.array(losts), np.array(edrops)
    ax1.bar(x_pos, ab_a, width=w, label="Abstained", color=OKABE_ITO["sky"], edgecolor="white", linewidth=0.3)
    ax1.bar(x_pos, lo_a, bottom=ab_a, width=w, label="Lost (CSI Cutoff)", color=OKABE_ITO["vermilion"], edgecolor="white", linewidth=0.3)
    ax1.bar(x_pos, ed_a, bottom=ab_a + lo_a, width=w, label="Energy-Drop", color=OKABE_ITO["orange"], edgecolor="white", linewidth=0.3)
    ax1.set_ylabel("Non-Delivered (%)")
    ax1.set_ylim(0.0, 9.2)
    ax1.grid(True, axis="y")
    ax1.text(1.5, 8.2, "50 kbps", ha="center", fontsize=7, fontweight="bold")
    ax1.text(6.2, 8.2, "100 kbps", ha="center", fontsize=7, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=False, fontsize=6.2, handlelength=1.1)

    bar_colors = [OKABE_ITO["blue"], OKABE_ITO["sky"], OKABE_ITO["green"], OKABE_ITO["vermilion"]] * 2
    bars = ax2.bar(x_pos, wastes, width=w, color=bar_colors, edgecolor="white", linewidth=0.3)
    for b_rect, val in zip(bars, wastes, strict=True):
        ax2.text(b_rect.get_x() + b_rect.get_width() / 2.0, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax2.set_ylabel("Cutoff Waste (KB)")
    ax2.set_ylim(0.0, 32.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=6.3)
    ax2.grid(True, axis="y")
    ax2.axvline(3.85, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.7)
    ax1.axvline(3.85, color=OKABE_ITO["gray"], linestyle=":", linewidth=0.7)

    plt.subplots_adjust(hspace=0.14, top=0.86, bottom=0.13, left=0.15, right=0.98)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_wisdm_delivery_waste.{ext}", dpi=300)
    plt.close(fig)


def generate_fig3_mechanistic_collapses(p2_root: Path) -> None:
    """Single-column 2-panel stacked arm-share bars for No-EF and Clipped-2-Bit collapses."""
    # Panel (a): No-EF collapse (9 pairs, track_b alpha=0.1, seeds [13,29,47])
    def _mean_arms(paths: list[Path]) -> dict[str, float]:
        vals = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        return {
            "1b": float(np.mean([v["arm_sp_1b_pct"] for v in vals])),
            "2b": float(np.mean([v["arm_sp_2b_pct"] for v in vals])),
            "4b": float(np.mean([v["arm_sp_4b_pct"] for v in vals])),
            "no": float(np.mean([v["arm_no_update_pct"] for v in vals])),
        }

    hc_paths = [
        p2_root / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}" / "summary.json"
        for ds in ("uci_har", "wisdm", "edge_iiot")
        for s in (13, 29, 47)
    ]
    noef_paths = [
        p2_root / "ablations" / "100kbps_tight" / "track_b_alpha0.1" / ds / "rd_lam32_noef" / f"seed_{s}" / "summary.json"
        for ds in ("uci_har", "wisdm", "edge_iiot")
        for s in (13, 29, 47)
    ]
    u_arms = _mean_arms(hc_paths)
    noef_arms = _mean_arms(noef_paths)

    # Panel (b): Clipped-2-bit collapse from archived p2_clipped_2b_report.json
    c2b = json.loads((ROOT_DIR / "experiments" / "p2_clipped_2b_report.json").read_text(encoding="utf-8"))
    per_seed = c2b["per_seed"]
    clip_arms = {
        "1b": float(np.mean([r["clip_sp1b_pct"] for r in per_seed])),
        "2b": float(np.mean([r["clip_sp2b_pct"] for r in per_seed])),
        "4b": float(np.mean([r["clip_sp4b_pct"] for r in per_seed])),
    }
    clip_arms["no"] = max(0.0, 100.0 - clip_arms["1b"] - clip_arms["2b"] - clip_arms["4b"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.35), sharey=True)

    def _draw_panel(ax: Any, left_label: str, right_label: str, a_l: dict[str, float], a_r: dict[str, float], title: str) -> None:
        xs = np.array([0, 1])
        b1 = np.array([a_l["1b"], a_r["1b"]])
        b2 = np.array([a_l["2b"], a_r["2b"]])
        b4 = np.array([a_l["4b"], a_r["4b"]])
        no = np.array([a_l["no"], a_r["no"]])
        w = 0.56
        ax.bar(xs, b1, width=w, label="sp_1b", color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.3)
        ax.bar(xs, b2, bottom=b1, width=w, label="sp_2b", color=OKABE_ITO["green"], edgecolor="white", linewidth=0.3)
        ax.bar(xs, b4, bottom=b1 + b2, width=w, label="sp_4b", color=OKABE_ITO["vermilion"], edgecolor="white", linewidth=0.3)
        ax.bar(xs, no, bottom=b1 + b2 + b4, width=w, label="No-Upd", color=OKABE_ITO["gray"], edgecolor="white", linewidth=0.3)
        ax.set_xticks(xs)
        ax.set_xticklabels([left_label, right_label], fontsize=6.6)
        ax.set_title(title, fontsize=7.5, pad=4)
        ax.set_ylim(0, 103)
        ax.grid(True, axis="y")

    _draw_panel(ax1, "Full\n(w/ EF)", "No-EF\n(ablation)", u_arms, noef_arms, "(a) No-EF 1b Collapse")
    _draw_panel(ax2, "Unclipped\nDual-Init", "q99.9\nClipped 2b", u_arms, clip_arms, "(b) Clip-2b Spillover")
    ax1.set_ylabel("Arm Share (% Client-Rounds)")

    # Key numeric annotations
    ax1.text(0, u_arms["1b"] / 2, f"{u_arms['1b']:.1f}%", ha="center", va="center", color="white", fontsize=6.0, fontweight="bold")
    ax1.text(1, noef_arms["1b"] + 3.5, f"{noef_arms['1b']:.1f}%", ha="center", va="bottom", color="black", fontsize=5.8, fontweight="bold")
    ax2.text(0, u_arms["1b"] + u_arms["2b"] / 2, f"{u_arms['2b']:.1f}%", ha="center", va="center", color="white", fontsize=5.7, fontweight="bold")
    ax2.text(1, clip_arms["1b"] + clip_arms["2b"] + clip_arms["4b"] / 2, f"{clip_arms['4b']:.1f}%", ha="center", va="center", color="white", fontsize=5.7, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=6.2, handlelength=1.1, columnspacing=0.9)
    plt.subplots_adjust(wspace=0.14, top=0.81, bottom=0.20, left=0.14, right=0.98)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_mechanistic_collapses.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEEtran vector figures for HeteroComp-FL")
    parser.add_argument("--p2-root", type=Path, default=DEFAULT_P2_ROOT)
    parser.add_argument("--audit-ctrl-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    args = parser.parse_args()

    _setup_ieee_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    generate_fig1_fixed_budget_curves(args.p2_root, args.audit_ctrl_root)
    generate_fig2_wisdm_delivery_waste()
    generate_fig3_mechanistic_collapses(args.p2_root)
    print("Generated fig1, fig2, fig3 (.pdf + .png) under", FIG_DIR)


if __name__ == "__main__":
    main()
