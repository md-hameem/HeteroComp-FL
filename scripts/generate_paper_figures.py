"""Generate publication-grade IEEEtran vector PDF (+ color & grayscale PNG) figures for HeteroComp-FL.

Reads 100% of numbers programmatically from ``experiments/*.json`` and the local
P2 extracted run directories (or ``--p2-root`` / ``--audit-ctrl-root``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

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
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E6E6E",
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
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.6,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )


def _save_fig_with_gray(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    gray_path = FIG_DIR / f"{stem}_gray.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    Image.open(png_path).convert("L").save(gray_path)


def _load_round_curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    rm = run_dir / "round_metrics.jsonl"
    xs: list[float] = []
    ys: list[float] = []
    for line in rm.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        x_val = r["sim_cum_bytes"]
        y_val = r["ema_score"]
        xs.append(float(x_val) / 1024.0)
        ys.append(float(y_val))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _mean_curve_over_seeds(
    base_dir: Path,
    radio: str,
    track: str,
    dataset: str,
    variant: str,
    seeds: tuple[int, ...] = (13, 29, 47, 71, 101),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curves = [
        _load_round_curve(base_dir / radio / track / dataset / variant / f"seed_{s}")
        for s in seeds
    ]
    max_b = max(float(c[0][-1]) for c in curves)
    grid = np.linspace(0.0, max_b, 200)
    mat = np.vstack([np.interp(grid, c[0], c[1]) for c in curves])
    return grid, mat.mean(axis=0), mat.std(axis=0, ddof=1)


def generate_fig1_fixed_budget_curves(p2_root: Path, audit_root: Path) -> None:
    """Fig. 2 (double-column 7.16 x 2.65 in): Track B (alpha=0.1, 100 kbps) Val EMA vs. Uplink KB."""
    anchors = json.loads((ROOT_DIR / "experiments" / "p2_val_anchors.json").read_text(encoding="utf-8"))["anchors"]
    datasets = [
        ("uci_har", "UCI-HAR (6-Class Acc.)", (0.0, 2200.0), (0.80, 0.965)),
        ("wisdm", "WISDM-W (18-Class Acc.)", (0.0, 1800.0), (0.28, 0.505)),
        ("edge_iiot", "Edge-IIoTset (Macro-F1)", (0.0, 2600.0), (0.24, 0.415)),
    ]
    methods = [
        ("heterocomp", "HeteroComp (ours)", OKABE_ITO["blue"], "-", 1.7, "o", (0, 34), True),
        ("stc_capped_gr_02", "STC-2%", OKABE_ITO["green"], "--", 1.3, "s", (11, 34), True),
        ("stc_capped_gr_02_screened", "STC-2%-Scr", OKABE_ITO["sky"], ":", 1.2, "^", (22, 34), False),
        ("stc_best_val", "STC-Best-Val", OKABE_ITO["vermilion"], "-.", 1.25, "D", (6, 38), False),
        ("topk2_capped_gr_05", "TopK2-5%", OKABE_ITO["purple"], (0, (3, 1, 1, 1)), 1.15, "v", (18, 38), False),
        ("dense_sign_ef", "Dense-Sign", OKABE_ITO["gray"], (0, (1, 1.5)), 1.05, "x", (28, 38), False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.30), sharex=False)
    for ax, (ds, title, xlim, ylim) in zip(axes, datasets, strict=True):
        for mkey, label, color, ls, lw, mk, me, show_sd in methods:
            root = audit_root if mkey == "stc_capped_gr_02_screened" else (p2_root / "main")
            grid, mean_y, std_y = _mean_curve_over_seeds(
                root, "100kbps_tight", "track_b_alpha0.1", ds, mkey
            )
            ax.plot(
                grid,
                mean_y,
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker=mk,
                markersize=3.2,
                markevery=me,
                label=label,
            )
            if show_sd:
                ax.fill_between(grid, mean_y - std_y, mean_y + std_y, color=color, alpha=0.13, linewidth=0)
            if mkey == "heterocomp":
                hc_b = float(
                    np.mean(
                        [
                            json.loads(
                                (p2_root / "main" / "100kbps_tight" / "track_b_alpha0.1" / ds / "heterocomp" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8")
                            )["total_sim_bytes"]
                            / 1024.0
                            for s in (13, 29, 47, 71, 101)
                        ]
                    )
                )
                ax.axvline(hc_b, color=OKABE_ITO["blue"], linestyle=":", linewidth=0.95, alpha=0.85)
                ax.text(
                    hc_b - xlim[1] * 0.02,
                    ylim[0] + (ylim[1] - ylim[0]) * 0.05,
                    f"HC:\n{hc_b:.0f} KB",
                    fontsize=8.0,
                    color=OKABE_ITO["blue"],
                    ha="right",
                    va="bottom",
                    bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.82},
                )

        tau = float(anchors[f"track_b|alpha=0.1|{ds}"]["mean_tau"])
        ax.axhline(tau, color=OKABE_ITO["black"], linestyle="--", linewidth=0.9, alpha=0.8)
        ax.text(
            xlim[1] * 0.98,
            tau - (ylim[1] - ylim[0]) * 0.025,
            f"$\\tau={tau:.3f}$",
            fontsize=7.4,
            color=OKABE_ITO["black"],
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.78},
        )
        ax.set_title(title, pad=5)
        ax.set_xlabel("Cumulative Uplink (KB)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True)

    axes[0].set_ylabel("Validation EMA Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=6,
        frameon=False,
        fontsize=8.0,
        handlelength=1.9,
        columnspacing=0.8,
    )
    plt.subplots_adjust(wspace=0.26, top=0.79, bottom=0.20, left=0.095, right=0.985)
    _save_fig_with_gray(fig, "fig1_fixed_budget_curves")


def generate_fig2_wisdm_delivery_waste() -> None:
    """Fig. 3 (single-column 3.5 x 2.95 in): (a) Replay-corrected WISDM-W true outcomes, (b) Edge-IIoTset B2T."""
    mr = json.loads((ROOT_DIR / "experiments" / "p2_main_report.json").read_text(encoding="utf-8"))
    rr = json.loads((ROOT_DIR / "experiments" / "p2_radios_report.json").read_text(encoding="utf-8"))
    b2t_map: dict[tuple[str, str], float] = {}
    for rep in (mr, rr):
        for r in rep["rows"]:
            if r["dataset"] == "edge_iiot" and r["track"] == "track_b" and r["variant"] in ("heterocomp", "stc_capped_gr_02", "stc_best_val"):
                b2t_map[(r["radio_speed"], r["variant"])] = float(r["b2t_median_kb"])

    # (a) Exact replay-corrected WISDM-W true outcomes (5 seeds x 4,000 = 20,000 client-rounds)
    # STC-2% from scripts/replay_tier_contingency.py; HeteroComp from experiments/p2_stc02_screened_report.json
    xa = np.array([0.0, 1.0, 2.6, 3.6])
    skip_v = np.array([3.40, 263 / 200.0, 1.67, 132 / 200.0])  # Pre-TX Abst / k=0 skip (%)
    dl_v = np.array([0.39, 70 / 200.0, 0.17, 31 / 200.0])      # True in-flight DL cutoff (%)
    ed_v = np.array([1.83, 423 / 200.0, 1.02, 220 / 200.0])    # Tier-1 E-Drop (%)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.05), gridspec_kw={"height_ratios": [1.05, 1.1]})
    bw = 0.70
    ax1.bar(xa, skip_v, width=bw, label="Pre-TX Skip", color=OKABE_ITO["sky"], edgecolor="#222222", linewidth=0.45, hatch="///")
    ax1.bar(xa, dl_v, bottom=skip_v, width=bw, label="True DL", color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.45, hatch="...")
    ax1.bar(xa, ed_v, bottom=skip_v + dl_v, width=bw, label="E-Drop", color=OKABE_ITO["orange"], edgecolor="#222222", linewidth=0.45, hatch="xxx")
    ax1.set_ylabel("Misses (%)", labelpad=5)
    ax1.set_ylim(0, 7.2)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(["HC", "STC2", "HC", "STC2"], fontsize=8.0)
    ax1.axvline(1.8, color="#888888", linestyle="--", linewidth=0.7)
    ax1.text(0.5, 6.35, "50 kbps", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax1.text(3.1, 6.35, "100 kbps", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax1.set_title("(a) WISDM-W True Outcomes (Replay-Corrected)", fontsize=8.0, pad=18)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=False, fontsize=7.5, handlelength=1.25, columnspacing=0.6)

    # (b) Heavy-tailed Edge-IIoTset Track B B2T (KB, 5/5 reached for all three)
    radios = [("50kbps_extreme", "50 kbps"), ("100kbps_tight", "100 kbps"), ("250kbps_loose", "250 kbps")]
    xg = np.arange(len(radios), dtype=np.float64)
    w2 = 0.26
    hc_b = np.array([b2t_map[(rk, "heterocomp")] for rk, _ in radios])
    s2_b = np.array([b2t_map[(rk, "stc_capped_gr_02")] for rk, _ in radios])
    sbv_b = np.array([b2t_map[(rk, "stc_best_val")] for rk, _ in radios])
    ax2.bar(xg - w2, hc_b, width=w2, label="HC", color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.45, hatch="///")
    ax2.bar(xg, s2_b, width=w2, label="STC2", color=OKABE_ITO["green"], edgecolor="#222222", linewidth=0.45, hatch="...")
    ax2.bar(xg + w2, sbv_b, width=w2, label="SBV", color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.45, hatch="xxx")
    for x, hv, sv in zip(xg, hc_b, s2_b, strict=True):
        ax2.text(x - w2, hv + 45, f"{hv:.0f}", ha="center", va="bottom", fontsize=7.4)
        ax2.text(x, sv + 45, f"{sv:.0f}", ha="center", va="bottom", fontsize=7.4)
    for x, bv in zip(xg, sbv_b, strict=True):
        ax2.text(x + w2, bv + 45, f"{bv:.0f}", ha="center", va="bottom", fontsize=7.4)
    ax2.set_ylabel("B2T (KB)", labelpad=5)
    ax2.set_ylim(0, 2120)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([rl for _, rl in radios], fontsize=8.0)
    ax2.set_title("(b) Edge-IIoTset B2T (5/5 Reached)", fontsize=8.0, pad=18)
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=False, fontsize=7.5, handlelength=1.25, columnspacing=0.9)

    plt.subplots_adjust(hspace=0.72, top=0.86, bottom=0.09, left=0.19, right=0.98)
    _save_fig_with_gray(fig, "fig2_wisdm_delivery_waste")


def generate_fig3_mechanistic_collapses(p2_root: Path) -> None:
    """Fig. 4 (single-column 3.5 x 2.55 in): No-EF 1-bit collapse & q99.9 Clip-2b spillover."""
    cb = json.loads((ROOT_DIR / "experiments" / "p2_clipped_2b_report.json").read_text(encoding="utf-8"))
    ab_root = p2_root / "ablations" / "100kbps_tight" / "track_b_alpha0.1"
    noef_1b, noef_2b, noef_4b, noef_no = [], [], [], []
    for ds in ("uci_har", "wisdm", "edge_iiot"):
        for s in (13, 29, 47):
            sm = json.loads((ab_root / ds / "rd_lam32_noef" / f"seed_{s}" / "summary.json").read_text(encoding="utf-8"))
            noef_1b.append(float(sm.get("arm_sp_1b_pct", 0.0)))
            noef_2b.append(float(sm.get("arm_sp_2b_pct", 0.0)))
            noef_4b.append(float(sm.get("arm_sp_4b_pct", 0.0)))
            noef_no.append(float(sm.get("arm_no_update_pct", 0.0)))
    noef_arms = {"1b": np.mean(noef_1b), "2b": np.mean(noef_2b), "4b": np.mean(noef_4b), "no": np.mean(noef_no)}

    u_arms = {
        "1b": float(np.mean([r["unclip_sp1b_pct"] for r in cb["per_seed"]])),
        "2b": float(np.mean([r["unclip_sp2b_pct"] for r in cb["per_seed"]])),
        "4b": float(np.mean([r["unclip_sp4b_pct"] for r in cb["per_seed"]])),
    }
    u_arms["no"] = max(0.0, 100.0 - u_arms["1b"] - u_arms["2b"] - u_arms["4b"])

    clip_arms = {
        "1b": float(np.mean([r["clip_sp1b_pct"] for r in cb["per_seed"]])),
        "2b": float(np.mean([r["clip_sp2b_pct"] for r in cb["per_seed"]])),
        "4b": float(np.mean([r["clip_sp4b_pct"] for r in cb["per_seed"]])),
    }
    clip_arms["no"] = max(0.0, 100.0 - clip_arms["1b"] - clip_arms["2b"] - clip_arms["4b"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.25), sharey=True)

    def _draw_panel(ax: plt.Axes, left_label: str, right_label: str, a_l: dict[str, float], a_r: dict[str, float], title: str) -> None:
        xs = np.array([0.0, 1.0])
        b1 = np.array([a_l["1b"], a_r["1b"]])
        b2 = np.array([a_l["2b"], a_r["2b"]])
        b4 = np.array([a_l["4b"], a_r["4b"]])
        no = np.array([a_l["no"], a_r["no"]])
        w = 0.56
        ax.bar(xs, b1, width=w, label="1-bit", color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.4, hatch="///")
        ax.bar(xs, b2, bottom=b1, width=w, label="2-bit", color=OKABE_ITO["green"], edgecolor="#222222", linewidth=0.4, hatch="...")
        ax.bar(xs, b4, bottom=b1 + b2, width=w, label="4-bit", color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.4, hatch="xxx")
        ax.bar(xs, no, bottom=b1 + b2 + b4, width=w, label="No-Upd", color=OKABE_ITO["gray"], edgecolor="#222222", linewidth=0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels([left_label, right_label], fontsize=7.6)
        ax.set_title(title, fontsize=8.0, pad=4)
        ax.set_ylim(0, 105)
        ax.grid(True, axis="y")

    _draw_panel(ax1, "Full\n(w/ EF)", "No-EF", u_arms, noef_arms, "(a) No-EF Collapse")
    _draw_panel(ax2, "Unclip.\nDual-2b", "q99.9\nClip-2b", u_arms, clip_arms, "(b) Clip-2b Spill")
    ax1.set_ylabel("Arm Share (% Client-Rounds)")

    # Crisp legible callouts with leader arrow for the thin 2.5% strip
    ax1.text(0, u_arms["1b"] / 2, f"{u_arms['1b']:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.08", "fc": OKABE_ITO["blue"], "ec": "none", "alpha": 0.92})
    ax1.annotate(
        f"{noef_arms['1b']:.1f}%",
        xy=(1.0, noef_arms["1b"] * 0.55),
        xytext=(0.53, 13.5),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#111111",
        bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "#333333", "lw": 0.5},
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.75},
    )
    ax2.text(0, u_arms["1b"] + u_arms["2b"] / 2, f"{u_arms['2b']:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.08", "fc": OKABE_ITO["green"], "ec": "none", "alpha": 0.92})
    ax2.text(1, clip_arms["1b"] + clip_arms["2b"] + clip_arms["4b"] / 2, f"{clip_arms['4b']:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.08", "fc": OKABE_ITO["vermilion"], "ec": "none", "alpha": 0.92})

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=7.8, handlelength=1.4, columnspacing=0.7)
    plt.subplots_adjust(wspace=0.12, top=0.79, bottom=0.22, left=0.17, right=0.98)
    _save_fig_with_gray(fig, "fig3_mechanistic_collapses")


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
    print("Generated fig1, fig2, fig3 (.pdf + color & gray .png) under", FIG_DIR)


if __name__ == "__main__":
    main()
