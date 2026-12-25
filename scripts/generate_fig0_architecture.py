"""Generate double-column IEEEtran vector architecture diagram (fig0_architecture.pdf + color/gray PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str = "#222222",
    fontsize: float = 8.0,
    lw: float = 0.9,
    ls: str = "-",
    bold: bool = False,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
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
    color: str = "#222222",
    lw: float = 1.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=4.2,head_width=2.5",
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
    # Double-column IEEEtran width: 7.16 x 1.90 in -> compact, >= 8 pt print labels, non-crossing arrows
    fig, ax = plt.subplots(figsize=(7.16, 1.90))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background group frames (distinct dash patterns for grayscale clarity)
    client_bg = FancyBboxPatch(
        (0.012, 0.255),
        0.655,
        0.715,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#F4F8FB",
        edgecolor="#0072B2",
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(client_bg)
    ax.text(
        0.026,
        0.935,
        "Client-Local Loop (Zero-malloc C11)",
        fontsize=8.3,
        fontweight="bold",
        color="#0072B2",
        va="center",
        zorder=2,
    )

    srv_bg = FancyBboxPatch(
        (0.755, 0.255),
        0.233,
        0.715,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#FAF4EE",
        edgecolor="#D55E00",
        linewidth=1.0,
        linestyle="-.",
        zorder=1,
    )
    ax.add_patch(srv_bg)
    ax.text(
        0.871,
        0.935,
        "Server",
        fontsize=8.3,
        fontweight="bold",
        color="#D55E00",
        ha="center",
        va="center",
        zorder=2,
    )

    # Top row inside client
    _box(ax, 0.032, 0.625, 0.145, 0.245, "15-step SGD\n$g_i^t$", "#FFFFFF", ec="#0072B2", fontsize=8.2)
    _box(ax, 0.215, 0.625, 0.155, 0.245, "EF Residual\n$r = g + e$", "#FFFFFF", ec="#0072B2", fontsize=8.2)
    _box(
        ax,
        0.410,
        0.625,
        0.238,
        0.245,
        "RD Arm Search $\\{1,2,4\\}$b\nDual-2b, Gate $\\delta_{\\min}{=}0.05$",
        "#D8E9F5",
        ec="#0072B2",
        fontsize=8.0,
        lw=1.1,
        bold=True,
    )

    # Bottom row inside client
    _box(
        ax,
        0.032,
        0.295,
        0.178,
        0.225,
        "CSI Budget\n$\\hat{R}_i \\to B_i^{\\max}$",
        "#FFF3CD",
        ec="#8C6D00",
        fontsize=8.0,
        ls="--",
    )
    _box(
        ax,
        0.245,
        0.295,
        0.135,
        0.225,
        "Abstain\n49 B* / 77 B",
        "#E9E9E9",
        ec="#555555",
        fontsize=8.0,
        ls=":",
    )
    _box(
        ax,
        0.410,
        0.295,
        0.238,
        0.225,
        "GR / Bitmask Codec\n+ HCP3 Frame (CRC-32)",
        "#DFF2E8",
        ec="#009E73",
        fontsize=8.0,
    )

    # Server boxes
    _box(ax, 0.778, 0.625, 0.188, 0.245, "Decode\nCRC-32 & Replay", "#FDE7D9", ec="#D55E00", fontsize=8.0)
    _box(ax, 0.778, 0.295, 0.188, 0.225, "Aggregate /\nACK or NACK", "#FDE7D9", ec="#D55E00", fontsize=8.0)

    # Bottom feedback bar (Damped EF) — clear below both client & server dashed boxes
    _box(
        ax,
        0.08,
        0.045,
        0.84,
        0.135,
        "ACK: $e_i^t \\leftarrow r - \\hat{g}^\\star$     |     Non-ACK / Abstain: $e_i^t \\leftarrow \\gamma e_i^{t-1}$ ($\\gamma = 0.9$)",
        "#FFFFFF",
        ec="#0072B2",
        fontsize=8.2,
    )

    # Top horizontal arrows inside client
    _arrow(ax, 0.186, 0.747, 0.207, 0.747)
    _arrow(ax, 0.379, 0.747, 0.402, 0.747)

    # CSI Budget -> RD Arm Search (routed straight UP inside left edge of RD, zero crossing with Abstain!)
    ax.plot([0.121, 0.121, 0.455], [0.530, 0.578, 0.578], color="#8C6D00", lw=0.95, ls="--", zorder=4)
    _arrow(ax, 0.455, 0.578, 0.455, 0.618, color="#8C6D00", lw=0.95, ls="--")

    # RD Arm Search -> GR/Bitmask (feasible) & Abstain (infeasible, routed right-of-CSI cleanly!)
    _arrow(ax, 0.555, 0.617, 0.555, 0.528, color="#009E73", lw=1.0)
    ax.plot([0.425, 0.425, 0.312], [0.617, 0.555, 0.555], color="#555555", lw=0.9, ls=":", zorder=4)
    _arrow(ax, 0.312, 0.555, 0.312, 0.528, color="#555555", lw=0.9, ls=":")

    # Uplink arrow (GR/Bitmask -> Server Decode)
    _arrow(ax, 0.656, 0.408, 0.770, 0.735, color="#B04800", lw=1.2)
    ax.text(
        0.711,
        0.770,
        "Fading\nUplink",
        fontsize=8.0,
        color="#8C3B00",
        ha="center",
        va="center",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.94},
        zorder=6,
    )

    # Server internal arrow
    _arrow(ax, 0.872, 0.617, 0.872, 0.528, color="#D55E00", lw=1.0)

    # Downlink ACK/NACK arrow routed cleanly BELOW dashed server outline (zero crowding)
    ax.plot([0.872, 0.872, 0.825], [0.287, 0.212, 0.212], color="#8C3B00", lw=1.05, zorder=4)
    _arrow(ax, 0.825, 0.212, 0.825, 0.188, color="#8C3B00", lw=1.05)
    ax.text(0.890, 0.205, "ACK / NACK", fontsize=8.0, color="#6E2E00", fontweight="bold", ha="left", va="center")

    # Abstain -> Damped EF box
    _arrow(ax, 0.312, 0.287, 0.312, 0.188, color="#555555", lw=0.9, ls=":")

    # Damped EF -> EF Residual (routed cleanly up the far-left edge outside CSI Budget)
    ax.plot([0.072, 0.008, 0.008, 0.200], [0.112, 0.112, 0.596, 0.596], color="#0072B2", lw=0.95, ls="--", zorder=2)
    _arrow(ax, 0.200, 0.596, 0.245, 0.618, color="#0072B2", lw=0.95, ls="--")

    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / "fig0_architecture.pdf"
    png_path = FIG_DIR / "fig0_architecture.png"
    gray_path = FIG_DIR / "fig0_architecture_gray.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    Image.open(png_path).convert("L").save(gray_path)
    print("Generated fig0_architecture.{pdf,png} + _gray.png under", FIG_DIR)


if __name__ == "__main__":
    generate_fig0_architecture()
