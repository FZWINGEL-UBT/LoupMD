"""Generate Fig. 1: LoupMD Architecture, Five-Tier Planner, and Wavefront Schematic.

Authored 1:1 at A4 text width (6.535 x 5.95 in) with generous box padding,
aligned top/bottom panel edges, and a minimalist Nature/Tufte focal-cobalt and
neutral-grey palette matching Figs. 2-6 (muted vermilion reserved strictly for
conditional CSR rebuild and 3-sweep O(N) contrast).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from plot_style import PALETTE, TEXT_WIDTH_IN, apply_style, panel_title

ROOT = Path(__file__).resolve().parents[1]


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#FFFFFF",
    ec: str = PALETTE["loup"],
    lw: float = 0.85,
    title_color: str = PALETTE["navy"],
    body_color: str = "#444A52",
    title_fs: float = 7.0,
    body_fs: float = 6.3,
    radius: float = 0.013,
    ls: str = "-",
    zorder: int = 3,
    ha: str = "center",
    title_ha: str | None = None,
    title_y: float = 0.77,
    body_y: float = 0.35,
    pad_x: float = 0.014,
    linespacing: float = 1.24,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    t_ha = title_ha if title_ha is not None else ha
    cx_t = x + w * 0.5 if t_ha == "center" else x + pad_x
    cx_b = x + w * 0.5 if ha == "center" else x + pad_x
    if body:
        ax.text(
            cx_t, y + h * title_y, title,
            ha=t_ha, va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )
        ax.text(
            cx_b, y + h * body_y, body,
            ha=ha, va="center", fontsize=body_fs,
            color=body_color, linespacing=linespacing, zorder=zorder + 1,
        )
    else:
        ax.text(
            cx_t, y + h * 0.5, title,
            ha=t_ha, va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )


def solid_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = PALETTE["loup"],
    lw: float = 1.05,
    zorder: int = 5,
    ms: float = 7.2,
) -> None:
    """Draw a straight arrow with a crisp solid shaft and clean triangular head."""
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=0.45,head_width=0.26",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle="-",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(patch)


def dashed_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#6B7280",
    lw: float = 0.95,
    ls: str = "--",
    zorder: int = 5,
    ms: float = 6.8,
) -> None:
    """Draw a dashed shaft ending in a clean solid arrowhead."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = (dx * dx + dy * dy) ** 0.5
    if dist <= 1e-6:
        return
    tip_len = min(0.014, dist * 0.38)
    ux, uy = dx / dist, dy / dist
    p_mid = (p1[0] - ux * tip_len, p1[1] - uy * tip_len)
    ax.plot([p0[0], p_mid[0]], [p0[1], p_mid[1]], color=color, lw=lw, ls=ls, zorder=zorder)
    solid_arrow(ax, p_mid, p1, color=color, lw=lw, zorder=zorder, ms=ms)


def poly_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = PALETTE["loup"],
    lw: float = 1.05,
    ls: str = "-",
    zorder: int = 5,
    ms: float = 7.2,
) -> None:
    """Draw an orthogonal polyline path ending in a single clean solid arrowhead."""
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_joinstyle="round", zorder=zorder)
    if ls == "-":
        solid_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, zorder=zorder, ms=ms)
    else:
        dashed_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, zorder=zorder, ms=ms)


def draw_hbracket(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    tick_h: float,
    label: str,
    above: bool = False,
    color: str = PALETTE["slate"],
    fs: float = 6.3,
) -> None:
    """Draw a clean horizontal dimension bracket with centered label."""
    sgn = -1.0 if above else 1.0
    ax.plot(
        [x0, x0, x1, x1],
        [y + sgn * tick_h, y, y, y + sgn * tick_h],
        color=color, lw=0.75, zorder=4,
    )
    va = "bottom" if above else "top"
    dy = 0.015 if above else -0.015
    ax.text(
        (x0 + x1) * 0.5, y + dy, label,
        ha="center", va=va, fontsize=fs, color=color, zorder=5,
    )


def draw_vbracket(
    ax: plt.Axes,
    x: float,
    y0: float,
    y1: float,
    tick_w: float,
    label: str,
    color: str = PALETTE["slate"],
    fs: float = 6.3,
    bold: bool = True,
) -> None:
    """Draw a clean left-facing vertical grouping bracket with rotated label."""
    ax.plot(
        [x + tick_w, x, x, x + tick_w],
        [y0, y0, y1, y1],
        color=color, lw=0.85, zorder=4,
    )
    ax.text(
        x - 0.022, (y0 + y1) * 0.5, label,
        rotation=90, ha="center", va="center",
        fontsize=fs, fontweight="bold" if bold else "normal",
        color=color, zorder=5,
    )


def build_fig1(out_path: Path | None = None) -> None:
    if out_path is None:
        out_path = ROOT / "figures" / "fig1_architecture.pdf"

    apply_style()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 5.85), dpi=300)
    # Use the full 6.535 in text width (1:1 print scale, zero LaTeX font upscaling)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.940, bottom=0.010)
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.10, 1.0], hspace=0.185,
        left=0.008, right=0.992, top=0.940, bottom=0.010,
    )

    # =========================================================================
    # PANEL A: Zero-PyTorch Runtime Architecture & GPU-Resident MD Loop
    # =========================================================================
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")

    panel_title(
        ax_a, "a",
        "Zero-PyTorch runtime architecture and GPU-resident CUDA-graph MD loop",
        x_letter_pt=0.0, x_title_pt=12.5, y_pt=3.5, title_fs=8.5,
    )

    # --- Left Container: One-Time Export (x = 0.002 .. 0.220) ---
    ax_a.add_patch(FancyBboxPatch(
        (0.002, 0.020), 0.218, 0.945,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#F7F8FA", edgecolor="#D0D5DC", linewidth=0.85, zorder=1,
    ))
    ax_a.text(
        0.111, 0.922, "One-Time Export",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#4A5058", zorder=2,
    )

    rounded_box(
        ax_a, 0.016, 0.625, 0.190, 0.245,
        "Pretrained MACE",
        "OMAT-0 · MH-1 · OFF24\nOMOL-0 · POLAR-1\n(unmodified weights)",
        fc="#FFFFFF", ec="#8B939C", lw=0.85,
        title_fs=6.9, body_fs=6.1, title_y=0.81, body_y=0.36, linespacing=1.24,
    )
    solid_arrow(ax_a, (0.111, 0.620), (0.111, 0.548), color=PALETTE["loup"], lw=1.05, ms=7.2)

    rounded_box(
        ax_a, 0.016, 0.165, 0.190, 0.378,
        "Binary .loup Bundle",
        "• Hermite radial splines\n• Folded linear chains\n• Factored products\n• Zero PyTorch deps",
        fc="#E8F1FA", ec=PALETTE["loup"], lw=0.90,
        title_color=PALETTE["loup"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.1, ha="left", title_ha="center",
        title_y=0.84, body_y=0.41, pad_x=0.012, linespacing=1.30,
    )

    # Clean native runtime pill at foot of export column (replaces dead-end box)
    ax_a.add_patch(FancyBboxPatch(
        (0.016, 0.044), 0.190, 0.086,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=PALETTE["loup"], edgecolor="none", zorder=3,
    ))
    ax_a.text(
        0.111, 0.087, "C++/CUDA · ROCm/HIP",
        ha="center", va="center", fontsize=6.2, fontweight="bold", color="#FFFFFF", zorder=4,
    )

    # --- Right Container: GPU-Resident MD Loop (x = 0.256 .. 0.998) ---
    ax_a.add_patch(FancyBboxPatch(
        (0.256, 0.020), 0.742, 0.945,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#F4F8FC", edgecolor="#5B92C7", linewidth=0.90, linestyle=(0, (4, 2.5)), zorder=1,
    ))
    ax_a.text(
        0.627, 0.922, "GPU-Resident CUDA-Graph MD Loop   (Tier 0 whole; Tiers 1–4 tiled)",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["loup"], zorder=2,
    )

    # Clean orthogonal elbow: Binary .loup Bundle -> 1. First Half-Step (collinear at y = 0.630)
    poly_arrow(
        ax_a,
        [(0.209, 0.440), (0.237, 0.440), (0.237, 0.630), (0.266, 0.630)],
        color=PALETTE["loup"], lw=1.10, ms=7.4,
    )

    # --- Col 1: First Half-Step & Conditional CSR Rebuild (x = 0.270 .. 0.464, w = 0.194) ---
    rounded_box(
        ax_a, 0.270, 0.485, 0.194, 0.290,
        "1. First Half-Step",
        "Verlet · Langevin · BAOAB\nCSVR · NHC · MTK-NPT\nVerlet skin check (s/2)",
        fc="#FFFFFF", ec=PALETTE["loup"], lw=0.90,
        title_fs=6.9, body_fs=6.05, title_y=0.83, body_y=0.38, linespacing=1.28,
    )

    solid_arrow(ax_a, (0.367, 0.481), (0.367, 0.346), color=PALETTE["vermilion"], lw=1.05, ms=7.2)
    ax_a.text(
        0.378, 0.414, r"$\Delta r > s/2$",
        ha="left", va="center", fontsize=6.4, fontweight="bold", color=PALETTE["vermilion"],
    )

    rounded_box(
        ax_a, 0.270, 0.052, 0.194, 0.290,
        "CSR Rebuild",
        "CUDA-graph branch\nLane-group binning\nAdaptive skin margin",
        fc="#FBF0EC", ec="#C46243", lw=0.85,
        title_color=PALETTE["vermilion"], body_color=PALETTE["navy"],
        title_fs=6.9, body_fs=6.1, title_y=0.82, body_y=0.37, linespacing=1.28,
    )

    # --- Col 2: Conservative Force & Virial Pass (x = 0.502 .. 0.764) ---
    ax_a.add_patch(FancyBboxPatch(
        (0.502, 0.048), 0.262, 0.730,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#FFFFFF", edgecolor=PALETTE["loup"], linewidth=0.90, zorder=2,
    ))
    ax_a.text(
        0.633, 0.744, "2. Force & Virial Pass",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["loup"], zorder=3,
    )

    rounded_box(
        ax_a, 0.514, 0.532, 0.238, 0.172,
        "Streamed Convolutions",
        "Hermite + $Y_{\\ell m}$; no $O(E)$ buffers\nAnalytic reverse; traceless $L = 3$",
        fc="#EAF2FA", ec="#5B92C7", lw=0.75,
        title_color=PALETTE["navy"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.15, title_y=0.77, body_y=0.33, linespacing=1.22,
    )
    solid_arrow(ax_a, (0.633, 0.528), (0.633, 0.476), color=PALETTE["loup"], lw=0.95, ms=6.8)

    rounded_box(
        ax_a, 0.514, 0.298, 0.238, 0.174,
        "Factored Products & TC",
        "SR: TF32 + FP16, fixed split-FP16\nPOLAR: FP32, row-H2 ($\\ell_{\\max,x}\\leq 1$)",
        fc="#FFFFFF", ec="#8AB5DC", lw=0.75,
        title_color=PALETTE["navy"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.15, title_y=0.77, body_y=0.33, linespacing=1.22,
    )
    dashed_arrow(ax_a, (0.633, 0.294), (0.633, 0.242), color="#6B7280", lw=0.90, ms=6.6)

    rounded_box(
        ax_a, 0.514, 0.064, 0.238, 0.174,
        "SPME & FourierD3",
        "38 $\\to$ 26 FFTs (30 with stress)\nExact virial · optional D3",
        fc="#F6F7F9", ec="#B8BEC6", lw=0.75,
        title_color=PALETTE["navy"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.15, title_y=0.77, body_y=0.33, linespacing=1.22,
    )

    # Arrows Col 1 -> Col 2 (main backbone collinear at y = 0.630)
    solid_arrow(ax_a, (0.467, 0.630), (0.499, 0.630), color=PALETTE["loup"], lw=1.05, ms=7.2)
    poly_arrow(
        ax_a,
        [(0.467, 0.197), (0.480, 0.197), (0.480, 0.556), (0.499, 0.556)],
        color=PALETTE["vermilion"], lw=1.0, ms=6.8,
    )

    # --- Col 3: Second Half-Step & Interfaces (exact mirror symmetry with Col 1!) ---
    rounded_box(
        ax_a, 0.796, 0.485, 0.190, 0.290,
        "3. Second Half-Step",
        "Velocity & cell update\nThermostat / barostat\nFinite PE & KE guard",
        fc="#FFFFFF", ec=PALETTE["loup"], lw=0.90,
        title_fs=6.8, body_fs=6.1, title_y=0.83, body_y=0.38, linespacing=1.28,
    )
    solid_arrow(ax_a, (0.767, 0.630), (0.793, 0.630), color=PALETTE["loup"], lw=1.05, ms=7.2)

    dashed_arrow(ax_a, (0.891, 0.481), (0.891, 0.346), color="#6B7280", lw=0.95, ms=6.8)
    ax_a.text(
        0.902, 0.414, "async",
        ha="left", va="center", fontsize=6.0, style="italic", color="#6B7280",
    )

    rounded_box(
        ax_a, 0.796, 0.052, 0.190, 0.290,
        "Interfaces & I/O",
        "Python · CLI · ASE\nLAMMPS pair style\nZero sync in blocks",
        fc="#F6F7F9", ec="#C4C8CC", lw=0.85,
        title_fs=6.9, body_fs=6.1, title_y=0.82, body_y=0.37, linespacing=1.28,
    )

    # Clean top feedback loop with generous vertical clearance
    poly_arrow(
        ax_a,
        [(0.891, 0.779), (0.891, 0.850), (0.367, 0.850), (0.367, 0.779)],
        color=PALETTE["loup"], lw=1.05, ms=7.2,
    )
    ax_a.text(
        0.633, 0.850, r"next step ($t \to t + \Delta t$)",
        ha="center", va="center", fontsize=6.5, fontweight="bold", color=PALETTE["loup"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#F4F8FC", ec="none"), zorder=6,
    )

    # =========================================================================
    # PANEL B (Left) & PANEL C (Right) — Exact aligned y = 0.024 .. 0.964
    # =========================================================================
    gs_b = gs[1].subgridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.065)

    # --- PANEL B: Automatic Five-Tier Capacity Planner ---
    ax_b = fig.add_subplot(gs_b[0])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    panel_title(
        ax_b, "b", "Automatic five-tier capacity planner",
        x_letter_pt=0.0, x_title_pt=12.5, y_pt=3.5, title_fs=8.5,
    )

    # Flush-aligned tier cards with clean rounded T0..T4 pills + right-aligned ceiling badges
    # Explicit 3-level hierarchy on left: GPU VRAM (T0-T2) -> + Host RAM (T3-T4) -> + NVMe SSD (T4 spill)
    tiers = [
        ("T0", "Whole-Cell GPU",
         "CUDA-graph MD; peak speed; all state in VRAM",
         "98k", PALETTE["loup"], "#EDF4FB", PALETTE["loup"], PALETTE["loup"], "#DCE9F6", PALETTE["loup"]),
        ("T1", "Folded Device Tiling",
         "Tried first when folded; device → host lists",
         "992k*", "#3676B2", "#F5F9FD", "#6B9FD0", PALETTE["navy"], "#E8F1FA", "#2B6296"),
        ("T2", "Device Wavefront Pool",
         "$L = 2$ SR, $N \\geq 2^{20}$; $O(N^{2/3})$ pool in VRAM",
         "9.84M", "#5E96C9", "#FAFCFE", "#9BBEE0", PALETTE["navy"], "#EDF4FB", "#3676B2"),
        ("T3", "Plain Aliased Host-State",
         "4-slot pinned-RAM ring; $O(N)$ host layer state",
         "9.84M*", "#7A8087", "#F6F7F9", "#B8BEC6", PALETTE["navy"], "#EAEDF0", "#4A5058"),
        ("T4", "Host Wavefront Pool",
         "Hugepage RAM; 2.76 $\\mu$s/at (242 GiB RSS)",
         "1.00B", "#343A40", "#FFFFFF", "#5A6068", PALETTE["navy"], "#343A40", "#FFFFFF"),
    ]

    x_card = 0.118
    w_card = 0.878
    h_box = 0.144
    dy = 0.171
    y_top = 0.820  # top = 0.964; T4 bottom = 0.820 - 4*0.171 = 0.136

    for idx, (badge, t_name, t_desc, cap_lbl, badge_fc, card_fc, ec, tc, cap_fc, cap_tc) in enumerate(tiers):
        y0 = y_top - idx * dy
        ax_b.add_patch(FancyBboxPatch(
            (x_card, y0), w_card, h_box,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=card_fc, edgecolor=ec, linewidth=0.85, zorder=2,
        ))
        # Rounded tier pill badge centered vertically on the left
        bw_p, bh_p = 0.088, 0.088
        bx_p = x_card + 0.022
        by_p = y0 + (h_box - bh_p) * 0.5
        ax_b.add_patch(FancyBboxPatch(
            (bx_p, by_p), bw_p, bh_p,
            boxstyle="round,pad=0.0,rounding_size=0.013",
            facecolor=badge_fc, edgecolor="none", zorder=3,
        ))
        ax_b.text(
            bx_p + bw_p * 0.5, y0 + h_box * 0.5, badge,
            ha="center", va="center", fontsize=6.5, fontweight="bold", color="#FFFFFF", zorder=4,
        )
        # Right-aligned ceiling badge (20 GB Ada, * = 16 GB A4000)
        cw_p, ch_p = 0.152, 0.084
        cx_p = x_card + w_card - cw_p - 0.020
        cy_p = y0 + (h_box - ch_p) * 0.5
        ax_b.add_patch(FancyBboxPatch(
            (cx_p, cy_p), cw_p, ch_p,
            boxstyle="round,pad=0.0,rounding_size=0.013",
            facecolor=cap_fc, edgecolor="none", zorder=3,
        ))
        ax_b.text(
            cx_p + cw_p * 0.5, y0 + h_box * 0.5, cap_lbl,
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=cap_tc, zorder=4,
        )
        # Flush-left title + single-line description
        tx = bx_p + bw_p + 0.026
        ax_b.text(
            tx, y0 + h_box * 0.68, t_name,
            ha="left", va="center", fontsize=6.85, fontweight="bold", color=tc, zorder=4,
        )
        ax_b.text(
            tx, y0 + h_box * 0.28, t_desc,
            ha="left", va="center", fontsize=5.85, color="#4A5058", zorder=4,
        )

    # Dashed NVMe SSD mmap spill sub-card directly beneath T4 (y = 0.022 .. 0.114, flush with Panel C bottom!)
    yn0, hn = 0.022, 0.094
    ax_b.add_patch(FancyBboxPatch(
        (x_card, yn0), w_card, hn,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#F6F7F9", edgecolor="#7A8087", linewidth=0.85, linestyle=(0, (3, 2)), zorder=2,
    ))
    ax_b.add_patch(FancyBboxPatch(
        (x_card + 0.022, yn0 + 0.016), 0.112, hn - 0.032,
        boxstyle="round,pad=0.0,rounding_size=0.011",
        facecolor="#E2E6EA", edgecolor="#7A8087", linewidth=0.55, zorder=3,
    ))
    ax_b.text(
        x_card + 0.022 + 0.056, yn0 + hn * 0.5, "NVMe",
        ha="center", va="center", fontsize=5.8, fontweight="bold", color="#343A40", zorder=4,
    )
    ax_b.text(
        x_card + 0.156, yn0 + hn * 0.5, "Opt-in SSD mmap spill beyond host RAM",
        ha="left", va="center", fontsize=5.9, color="#3E444C", zorder=4,
    )
    cw_p, ch_p = 0.152, 0.062
    cx_p = x_card + w_card - cw_p - 0.020
    ax_b.add_patch(FancyBboxPatch(
        (cx_p, yn0 + (hn - ch_p) * 0.5), cw_p, ch_p,
        boxstyle="round,pad=0.0,rounding_size=0.011",
        facecolor="#FFFFFF", edgecolor="#7A8087", linewidth=0.65, linestyle="--", zorder=3,
    ))
    ax_b.text(
        cx_p + cw_p * 0.5, yn0 + hn * 0.5, "> RAM",
        ha="center", va="center", fontsize=5.95, fontweight="bold", color="#343A40", zorder=4,
    )

    # Clean three-level memory brackets on left (GPU VRAM / + Host RAM / + SSD)
    draw_vbracket(ax_b, 0.090, y_top - 2 * dy + 0.008, y_top + h_box - 0.008, 0.016,
                  "GPU VRAM", color=PALETTE["loup"], fs=6.2, bold=True)
    draw_vbracket(ax_b, 0.090, y_top - 4 * dy + 0.008, y_top - 3 * dy + h_box - 0.008, 0.016,
                  "+ Host RAM", color="#4A5058", fs=6.0, bold=True)
    draw_vbracket(ax_b, 0.090, yn0 + 0.006, yn0 + hn - 0.006, 0.016,
                  "SSD", color="#7A8087", fs=5.7, bold=True)
    solid_arrow(ax_b, (0.018, 0.890), (0.018, 0.042), color="#9AA0A8", lw=0.90, ms=6.6)
    ax_b.text(0.018, 0.912, "$N$", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#5A6068")

    # --- PANEL C: Wavefront Lifetime & Axis Screening ---
    ax_c = fig.add_subplot(gs_b[1])
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.axis("off")

    panel_title(
        ax_c, "c", "Wavefront lifetime and axis screening",
        x_letter_pt=0.0, x_title_pt=12.5, y_pt=3.5, title_fs=8.5,
    )

    # Top card: 3-Sweep vs Wavefront (y = 0.476 .. 0.964 — flush with Panel B top!)
    ax_c.add_patch(FancyBboxPatch(
        (0.008, 0.476), 0.986, 0.488,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#FFFFFF", edgecolor="#D0D5DC", linewidth=0.85, zorder=1,
    ))

    # Left sub-grid: 3-Sweep O(N) — exact level match with Wavefront header (y = 0.926, fs = 7.1)
    ax_c.text(
        0.246, 0.926, r"3-Sweep Tiling: $O(N)$",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color=PALETTE["vermilion"],
    )
    n_planes = 10
    gx0, gy0, gw, gh = 0.036, 0.628, 0.420, 0.212
    pw = gw / n_planes
    for p in range(n_planes):
        ax_c.add_patch(Rectangle(
            (gx0 + p * pw + 0.003, gy0), pw - 0.006, gh,
            facecolor="#FBF0EC", edgecolor="#C46243", linewidth=0.65, zorder=2,
        ))
    ax_c.text(
        0.246, 0.548, "All $N$ layer-1 rows live\nacross all 3 sweeps",
        ha="center", va="center", fontsize=6.4, color="#4A5058", linespacing=1.24,
    )

    # Hairline dotted divider
    ax_c.plot([0.488, 0.488], [0.502, 0.942], color="#D0D5DC", lw=0.75, ls=":", zorder=2)

    # Right sub-grid: Wavefront O(N^{2/3})
    ax_c.text(
        0.742, 0.926, r"Wavefront: $O(N^{2/3})$",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color=PALETTE["loup"],
    )
    gx1 = 0.524
    # Subtle sweep-direction indicator with generous vertical breathing room
    solid_arrow(
        ax_c, (gx1 + 3.0 * pw, 0.870), (gx1 + 6.4 * pw, 0.870),
        color="#5B92C7", lw=0.80, ms=5.5,
    )
    ax_c.text(
        gx1 + 6.7 * pw, 0.870, "sweep",
        ha="left", va="center", fontsize=6.0, style="italic", color="#5B92C7",
    )

    plane_styles = [
        ("#63686E", "#2D3238", "-"),            # 0: periodic seam
        ("#E9ECEF", "#9AA0A8", "-"),            # 1: freed
        ("#E9ECEF", "#9AA0A8", "-"),            # 2: freed
        ("#8AB5DC", PALETTE["loup"], "-"),      # 3: halo
        (PALETTE["loup"], "#0E3963", "-"),      # 4: active visit
        ("#8AB5DC", PALETTE["loup"], "-"),      # 5: halo
        ("#FFFFFF", "#9AA0A8", "--"),           # 6: unbuilt
        ("#FFFFFF", "#9AA0A8", "--"),           # 7: unbuilt
        ("#FFFFFF", "#9AA0A8", "--"),           # 8: unbuilt
        ("#63686E", "#2D3238", "-"),            # 9: periodic seam
    ]
    for p, (fc, ec, ls) in enumerate(plane_styles):
        ax_c.add_patch(Rectangle(
            (gx1 + p * pw + 0.003, gy0), pw - 0.006, gh,
            facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=0.70, zorder=2,
        ))

    # Crisp square 5-item legend below right grid
    sw_w, sw_h = 0.025, 0.030
    leg_items = [
        (0.514, 0.576, PALETTE["loup"], "#0E3963", "-", "active"),
        (0.684, 0.576, "#8AB5DC", PALETTE["loup"], "-", "halo"),
        (0.832, 0.576, "#63686E", "#2D3238", "-", "seam"),
        (0.514, 0.518, "#E9ECEF", "#9AA0A8", "-", "freed"),
        (0.684, 0.518, "#FFFFFF", "#9AA0A8", "--", "unbuilt"),
    ]
    for lx, ly, lfc, lec, lls, ltxt in leg_items:
        ax_c.add_patch(Rectangle(
            (lx, ly - sw_h * 0.5), sw_w, sw_h,
            fc=lfc, ec=lec, ls=lls, lw=0.65, zorder=3,
        ))
        ax_c.text(
            lx + sw_w + 0.012, ly, ltxt,
            ha="left", va="center", fontsize=6.2, color=PALETTE["navy"],
        )

    # Bottom card: Periodic Occupied-Span Axis Screen (y = 0.022 .. 0.436 — flush with Panel B bottom!)
    ax_c.add_patch(FancyBboxPatch(
        (0.008, 0.022), 0.986, 0.414,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor="#F4F8FC", edgecolor="#8AB5DC", linewidth=0.85, zorder=1,
    ))
    ax_c.text(
        0.036, 0.396, "Periodic Occupied-Span Axis Screen",
        ha="left", va="center", fontsize=7.1, fontweight="bold", color=PALETTE["loup"],
    )

    # Vacuum slab bar with clean generous bracket offsets
    bx0, by0, bw, bh = 0.038, 0.142, 0.406, 0.114
    slab_w = 0.072
    ax_c.add_patch(Rectangle((bx0, by0), bw, bh, fc="#FFFFFF", ec="#7A828C", lw=0.75, ls="--", zorder=2))
    ax_c.add_patch(Rectangle((bx0, by0), slab_w, bh, fc=PALETTE["loup"], ec="none", alpha=0.92, zorder=3))
    ax_c.add_patch(Rectangle((bx0 + bw - slab_w, by0), slab_w, bh, fc=PALETTE["loup"], ec="none", alpha=0.92, zorder=3))
    ax_c.text(
        bx0 + bw * 0.5, by0 + bh * 0.5, "vacuum gap",
        ha="center", va="center", fontsize=6.4, color="#5A6068", style="italic", zorder=4,
    )

    draw_hbracket(
        ax_c, bx0 + slab_w, bx0 + bw - slab_w, by0 + bh + 0.030, 0.015,
        r"gap $= L - S$", above=True, color=PALETTE["loup"], fs=6.4,
    )
    draw_hbracket(
        ax_c, bx0, bx0 + bw, by0 - 0.030, 0.015,
        r"periodic box $L$", above=False, color="#5A6068", fs=6.4,
    )

    # Spacious formula pill + aligned explanation on right half
    ax_c.text(
        0.484, 0.285, r"$S = L - \max_j (x_{j+1} - x_j)$",
        ha="left", va="center", fontsize=6.7, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFFFFF", ec="#8AB5DC", lw=0.75), zorder=4,
    )
    ax_c.text(
        0.484, 0.122,
        "Align largest span $S$ with\nsweep axis 0 before tiling\nto prevent VRAM blowup",
        ha="left", va="center", fontsize=6.4, color="#2D333B", linespacing=1.26,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_fig1()
