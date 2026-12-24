"""Generate crisp single-column IEEEtran vector architecture diagram (fig0_architecture.pdf + .png)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str = "#333333",
    fontsize: float = 5.4,
    lw: float = 0.7,
    bold: bool = False,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#111111",
        linespacing=1.18,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#333333",
    lw: float = 0.8,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=3.0,head_width=1.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def generate_fig0_architecture() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.5, 2.08))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background group frames
    client_bg = FancyBboxPatch(
        (0.012, 0.255),
        0.635,
        0.71,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        facecolor="#F4F8FB",
        edgecolor="#0072B2",
        linewidth=0.7,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(client_bg)
    ax.text(
        0.028,
        0.935,
        "Client-Local Loop (Zero-malloc C11)",
        fontsize=5.2,
        fontweight="bold",
        color="#0072B2",
        va="center",
        zorder=2,
    )

    srv_bg = FancyBboxPatch(
        (0.755, 0.255),
        0.233,
        0.71,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        facecolor="#F9F6F2",
        edgecolor="#D55E00",
        linewidth=0.7,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(srv_bg)
    ax.text(
        0.871,
        0.935,
        "Server",
        fontsize=5.2,
        fontweight="bold",
        color="#D55E00",
        ha="center",
        va="center",
        zorder=2,
    )

    # Top row inside client
    _box(ax, 0.032, 0.64, 0.145, 0.23, "15-step\nSGD\n$g_i^t$", "#FFFFFF", ec="#0072B2", fontsize=5.2)
    _box(ax, 0.215, 0.64, 0.155, 0.23, "EF Res.\n$r = g + e$", "#FFFFFF", ec="#0072B2", fontsize=5.2)
    _box(
        ax,
        0.410,
        0.64,
        0.218,
        0.23,
        "RD Arm Search\n$\\{1,2,4\\}$b, Dual-2b\nGate $\\delta_{\\min}=0.05$",
        "#DCEBF5",
        ec="#0072B2",
        bold=True,
        fontsize=4.8,
    )

    # Bottom row inside client (CSI Budget | Abstain | GR + HCP3)
    _box(ax, 0.032, 0.30, 0.175, 0.22, "CSI Budget\n$\\hat{R}_i\\to B_i^{\\max}$\n($T_{\\max}, E_{\\max}$)", "#FFF2CC", ec="#B78900", fontsize=4.8)
    _box(ax, 0.245, 0.30, 0.130, 0.22, "Abstain\n77 B\n(0 pay.)", "#EAEAEA", ec="#666666", fontsize=4.8)
    _box(ax, 0.410, 0.30, 0.218, 0.22, "GR / Bitmask\n+ HCP3 Frame\n(CRC-32)", "#E2F0E9", ec="#009E73", fontsize=5.0)

    # Server boxes
    _box(ax, 0.778, 0.64, 0.188, 0.23, "Decode\nCRC-32 &\nReplay", "#FDE8DC", ec="#D55E00", fontsize=5.0)
    _box(ax, 0.778, 0.30, 0.188, 0.22, "Agg. /\nACK or\nNACK", "#FDE8DC", ec="#D55E00", fontsize=5.0)

    # Bottom feedback bar (Damped EF) — wide enough to comfortably contain math text
    _box(
        ax,
        0.06,
        0.035,
        0.82,
        0.145,
        "ACK: $e_i^t \\leftarrow r - \\hat{g}^\\star$   |   Non-ACK / Abstain: $e_i^t \\leftarrow \\gamma e_i^{t-1}$ ($\\gamma = 0.9$)",
        "#FFFFFF",
        ec="#0072B2",
        fontsize=4.9,
    )

    # Top horizontal arrows inside client
    _arrow(ax, 0.187, 0.755, 0.205, 0.755)
    _arrow(ax, 0.380, 0.755, 0.400, 0.755)

    # CSI Budget -> RD Arm Search (routed cleanly up-right through middle gap)
    _arrow(ax, 0.195, 0.530, 0.402, 0.695, color="#B78900", lw=0.7)

    # RD Arm Search -> GR/Bitmask (feasible) & Abstain (infeasible)
    _arrow(ax, 0.519, 0.630, 0.519, 0.530, color="#009E73", lw=0.75)
    _arrow(ax, 0.435, 0.630, 0.330, 0.530, color="#666666", lw=0.65, ls="--")

    # Uplink arrow (GR/Bitmask -> Server Decode, clean gap with zero overlap)
    _arrow(ax, 0.638, 0.415, 0.768, 0.740, color="#D55E00", lw=0.85)
    ax.text(
        0.701,
        0.650,
        "Fading\nUplink",
        fontsize=4.7,
        color="#D55E00",
        ha="center",
        va="center",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
        zorder=6,
    )

    # Server internal arrow
    _arrow(ax, 0.872, 0.630, 0.872, 0.530, color="#D55E00", lw=0.8)

    # Downlink ACK/NACK arrow -> Damped EF box
    _arrow(ax, 0.872, 0.290, 0.805, 0.190, color="#D55E00", lw=0.75)
    ax.text(0.892, 0.228, "ACK / NACK", fontsize=4.6, color="#D55E00", ha="center", va="center")

    # Abstain -> Damped EF box (dashed gray)
    _arrow(ax, 0.310, 0.290, 0.310, 0.190, color="#666666", lw=0.65, ls="--")

    # Damped EF -> EF Residual (routed cleanly up the far-left edge outside CSI Budget)
    ax.plot([0.050, 0.008, 0.008, 0.220], [0.107, 0.107, 0.585, 0.585], color="#0072B2", lw=0.7, linestyle="--", zorder=2)
    _arrow(ax, 0.220, 0.585, 0.255, 0.632, color="#0072B2", lw=0.7, ls="--")

    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_architecture.{ext}", dpi=300)
    plt.close(fig)
    print("Generated fig0_architecture.{pdf,png} under", FIG_DIR)


if __name__ == "__main__":
    generate_fig0_architecture()
