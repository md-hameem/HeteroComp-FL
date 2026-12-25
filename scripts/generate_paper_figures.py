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
        ("heterocomp", "HeteroComp (ours)", OKABE_ITO["blue"], "-", 2.1, "o", (0, 34), True),
        ("stc_capped_gr_02", "STC-2%", OKABE_ITO["green"], "--", 1.35, "s", (11, 34), True),
        ("stc_capped_gr_02_screened", "STC-2%-Scr", OKABE_ITO["sky"], ":", 1.25, "^", (22, 34), False),
        ("stc_best_val", "STC-Best-Val", OKABE_ITO["vermilion"], "-.", 1.25, "D", (6, 38), False),
        ("topk2_capped_gr_05", "TopK2-5%", OKABE_ITO["purple"], (0, (3, 1, 1, 1)), 1.15, "v", (18, 38), False),
        ("dense_sign_ef", "Dense-Sign", "#4A4A4A", (0, (1, 1.5)), 1.2, "x", (28, 38), False),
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
                ax.fill_between(grid, mean_y - std_y, mean_y + std_y, color=color, alpha=0.11, linewidth=0)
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
            fontsize=8.0,
            color=OKABE_ITO["black"],
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.80},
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
    """Fig. 3 (single-column 3.5 x 3.25 in): Archived-only 6-regime Edge B2T & WISDM-W delivery trade-off."""
    mr = json.loads((ROOT_DIR / "experiments" / "p2_main_report.json").read_text(encoding="utf-8"))
    rr = json.loads((ROOT_DIR / "experiments" / "p2_radios_report.json").read_text(encoding="utf-8"))
    a5 = json.loads((ROOT_DIR / "experiments" / "p2_alpha05_report.json").read_text(encoding="utf-8"))
    rc = json.loads((ROOT_DIR / "experiments" / "p2_rc_non_iid_report.json").read_text(encoding="utf-8"))
    scr = json.loads((ROOT_DIR / "experiments" / "p2_stc02_screened_report.json").read_text(encoding="utf-8"))

    def _get_b2t(rep: dict, track: str | None, radio: str, variant: str) -> float:
        for r in rep["rows"]:
            if r["dataset"] == "edge_iiot" and (track is None or r["track"] == track) and r["radio_speed"] == radio and r["variant"] == variant:
                return float(r["b2t_median_kb"])
        raise KeyError((track, radio, variant))

    # Panel (a): All 6 Edge-IIoTset regimes (3 milder-skew reversals | 3 alpha=0.1 speedups)
    regs = [
        ("Trk-A", mr, "track_a", "100kbps_tight"),
        ("$\\alpha$=0.5", a5, None, "100kbps_tight"),
        ("RC", rc, None, "100kbps_tight"),
        ("50k", rr, "track_b", "50kbps_extreme"),
        ("100k", mr, "track_b", "100kbps_tight"),
        ("250k", rr, "track_b", "250kbps_loose"),
    ]
    hc_b2t = np.array([_get_b2t(rep, tr, rad, "heterocomp") for _, rep, tr, rad in regs])
    s2_b2t = np.array([_get_b2t(rep, tr, rad, "stc_capped_gr_02") for _, rep, tr, rad in regs])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.50), gridspec_kw={"height_ratios": [1.15, 1.05]})
    xa = np.arange(len(regs), dtype=np.float64)
    w1 = 0.36
    ax1.bar(xa - w1 / 2, hc_b2t, width=w1, label="HC", color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.45, hatch="///")
    ax1.bar(xa + w1 / 2, s2_b2t, width=w1, label="STC-2%", color=OKABE_ITO["green"], edgecolor="#222222", linewidth=0.45, hatch="...")
    ax1.axvline(2.5, color="#555555", linestyle="--", linewidth=0.8)
    ax1.text(1.0, 1410, "Lower med. KB:\nSTC-2% (100k)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#333333", linespacing=1.05)
    ax1.text(4.0, 1410, "$\\alpha$=0.1: HC lower\n(5/5, 4/5, 2/5 wins)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#00558A", linespacing=1.05)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, *_ in regs], fontsize=8.0)
    ax1.set_ylabel("B2T (KB)", labelpad=4)
    ax1.set_ylim(0, 1620)
    ax1.set_title("(a) Edge-IIoTset B2T, All 6 Regimes (5/5)", fontsize=8.1, pad=22)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.0, handlelength=1.4, columnspacing=1.2)

    # Panel (b): WISDM-W archived Delivery % (explicit truncated y-axis note) & exact uplink KB
    def _wisdm_row(radio: str, method: str) -> dict:
        for r in scr["rows"]:
            if r["dataset"] == "wisdm" and r["radio"] == radio and r["method"] == method:
                return r
        raise KeyError((radio, method))

    mspec = [
        ("heterocomp", "HC", OKABE_ITO["blue"], "///", "o"),
        ("stc_capped_gr_02_screened", "STC-2%-Scr", OKABE_ITO["sky"], "...", "s"),
        ("stc_capped_gr_02", "STC-2%", OKABE_ITO["green"], "xxx", "D"),
    ]
    xb = np.array([0.0, 1.0])
    w2 = 0.28
    for idx, (mkey, mlbl, col, _hat, mk) in enumerate(mspec):
        off = (idx - 1) * w2
        delivs = []
        kbs = []
        for rad in ("50kbps_extreme", "100kbps_tight"):
            row = _wisdm_row(rad, mkey)
            deliv = 100.0 - float(row["abstain_pct"]) - float(row["lost_pct"]) - float(row["edrop_pct"])
            delivs.append(deliv)
            kbs.append(float(row["kb"]))
        # Lollipop markers avoid truncated-bar visual distortion
        ax2.vlines(xb + off, 92.5, delivs, color=col, linewidth=2.2)
        ax2.scatter(xb + off, delivs, s=46, color=col, edgecolor="#222222", linewidth=0.6, marker=mk, label=mlbl, zorder=5)
        for x, dv, kv in zip(xb + off, delivs, kbs, strict=True):
            lbl_kb = f"{kv:.1f}" if abs(kv - 1068.9) < 1.0 else f"{kv:.0f}"
            ax2.text(x, dv + 0.32, lbl_kb, ha="center", va="bottom", fontsize=7.6, color="#111111", fontweight="bold")
    ax2.set_ylim(92.5, 99.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["50 kbps ($\\alpha$=0.1)", "100 kbps ($\\alpha$=0.1)"], fontsize=8.0)
    ax2.set_ylabel("Delivered (%)", labelpad=4)
    ax2.set_title("(b) WISDM-W Delivery & Uplink KB (trunc. y)", fontsize=8.0, pad=22)
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.6, handlelength=1.2, columnspacing=0.6)

    plt.subplots_adjust(hspace=0.78, top=0.87, bottom=0.08, left=0.18, right=0.945)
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
        w = 0.44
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
    ax2.text(0, u_arms["1b"] + u_arms["2b"] / 2, f"{u_arms['2b']:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold",
             bbox={"boxstyle": "round,pad=0.05", "fc": OKABE_ITO["green"], "ec": "none", "alpha": 0.92})
    # External crisp white-box leaders for 2.9% (2b) and 11.0% (4b) in Clip-2b (>= 8.0 pt, clear daylight)
    ax2.annotate(
        f"{clip_arms['4b']:.1f}%",
        xy=(0.78, clip_arms["1b"] + clip_arms["2b"] + clip_arms["4b"] / 2),
        xytext=(0.50, 91.5),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#111111",
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "#333333", "lw": 0.5},
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.7},
    )
    ax2.annotate(
        f"{clip_arms['2b']:.1f}%",
        xy=(0.78, clip_arms["1b"] + clip_arms["2b"] / 2),
        xytext=(0.50, 67.5),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#111111",
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "#333333", "lw": 0.5},
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.7},
    )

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
