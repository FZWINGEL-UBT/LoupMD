"""Generate Fig. 1: LoupMD Architecture, Five-Tier Planner, and Wavefront Schematic.

Authored 1:1 at A4 text width (6.535 x 6.05 in) with >= 6.5 pt body text and
unified cobalt-blue / neutral-grey palette matching Figs. 2-6 (vermilion accent
reserved strictly for conditional CSR rebuild and 3-sweep O(N) contrast).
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
    lw: float = 0.95,
    title_color: str = PALETTE["navy"],
    body_color: str = PALETTE["slate"],
    title_fs: float = 7.2,
    body_fs: float = 6.5,
    radius: float = 0.014,
    ls: str = "-",
    zorder: int = 3,
    ha: str = "center",
    title_ha: str | None = None,
    title_y: float = 0.78,
    body_y: float = 0.36,
    pad_x: float = 0.012,
    linespacing: float = 1.24,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",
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
    lw: float = 1.15,
    zorder: int = 5,
    ms: float = 8.0,
) -> None:
    """Draw a straight arrow with a crisp solid shaft and solid arrowhead."""
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=0.46,head_width=0.27",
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
    color: str = PALETTE["slate"],
    lw: float = 1.0,
    ls: str = "--",
    zorder: int = 5,
    ms: float = 7.6,
) -> None:
    """Draw a dashed shaft with a solid (non-jagged) arrowhead at p1."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = (dx * dx + dy * dy) ** 0.5
    if dist <= 1e-6:
        return
    tip_len = min(0.015, dist * 0.42)
    ux, uy = dx / dist, dy / dist
    p_mid = (p1[0] - ux * tip_len, p1[1] - uy * tip_len)
    ax.plot([p0[0], p_mid[0]], [p0[1], p_mid[1]], color=color, lw=lw, ls=ls, zorder=zorder)
    solid_arrow(ax, p_mid, p1, color=color, lw=lw, zorder=zorder, ms=ms)


def poly_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = PALETTE["loup"],
    lw: float = 1.15,
    ls: str = "-",
    zorder: int = 5,
    ms: float = 8.0,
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


def draw_bracket(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    tick_h: float,
    label: str,
    above: bool = False,
    color: str = PALETTE["slate"],
    fs: float = 6.5,
) -> None:
    """Draw a clean horizontal dimension bracket with centered label."""
    sgn = -1.0 if above else 1.0
    ax.plot([x0, x0, x1, x1], [y + sgn * tick_h, y, y, y + sgn * tick_h],
            color=color, lw=0.8, zorder=4)
    va = "bottom" if above else "top"
    dy = 0.012 if above else -0.012
    ax.text((x0 + x1) * 0.5, y + dy, label, ha="center", va=va,
            fontsize=fs, color=color, zorder=5)


def build_fig1(out_path: Path | None = None) -> None:
    if out_path is None:
        out_path = ROOT / "figures" / "fig1_architecture.pdf"

    apply_style()
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.05), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.16)

    # =========================================================================
    # PANEL A: Zero-PyTorch Runtime & GPU-Resident CUDA-Graph MD Loop
    # =========================================================================
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")

    panel_title(
        ax_a, "a",
        "Zero-PyTorch runtime architecture and GPU-resident CUDA-graph MD loop",
        x_letter_pt=0.0, x_title_pt=12.5, y_pt=3.0, title_fs=8.5,
    )

    # Left container: One-Time Export (x = 0.002..0.214)
    ax_a.add_patch(FancyBboxPatch(
        (0.002, 0.018), 0.212, 0.944,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor=PALETTE["gray_card"], edgecolor=PALETTE["gray_border"], linewidth=0.9, zorder=1,
    ))
    ax_a.text(
        0.108, 0.928, "One-Time Export",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["slate"], zorder=2,
    )

    rounded_box(
        ax_a, 0.012, 0.680, 0.192, 0.205,
        "Pretrained MACE",
        "OMAT-0, MH-1, OFF24\nOMOL-0, POLAR-1\n(unmodified weights)",
        fc="#FFFFFF", ec=PALETTE["slate"], lw=0.9,
        title_fs=7.1, body_fs=6.5, title_y=0.81, body_y=0.36,
    )
    rounded_box(
        ax_a, 0.012, 0.275, 0.192, 0.340,
        "Binary .loup File",
        "• Hermite splines\n  (FP32 L0; 8 B deep)\n• Folded species/lin.\n• Factored products",
        fc=PALETTE["loup_light"], ec=PALETTE["loup"], lw=1.0,
        title_fs=7.1, body_fs=6.5, ha="left", title_ha="center",
        title_y=0.87, body_y=0.40, pad_x=0.008, linespacing=1.22,
    )
    rounded_box(
        ax_a, 0.012, 0.038, 0.192, 0.172,
        "C++/CUDA Core",
        "Zero PyTorch deps\n(+ ROCm/HIP build)",
        fc=PALETTE["loup"], ec=PALETTE["loup"], lw=0.95,
        title_color="#FFFFFF", body_color="#E3EFF9",
        title_fs=6.9, body_fs=6.5, title_y=0.73, body_y=0.31,
    )
    solid_arrow(ax_a, (0.108, 0.675), (0.108, 0.620), color=PALETTE["loup"], ms=7.6)
    dashed_arrow(ax_a, (0.108, 0.270), (0.108, 0.215), color=PALETTE["loup"], ls="--", ms=7.6)

    # Right container: GPU-Resident MD Loop (x = 0.250..0.998)
    ax_a.add_patch(FancyBboxPatch(
        (0.250, 0.018), 0.748, 0.944,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor=PALETTE["loup_pale"], edgecolor=PALETTE["loup"], linewidth=1.05, linestyle="--", zorder=1,
    ))
    ax_a.text(
        0.624, 0.928, "GPU-Resident CUDA-Graph MD Loop  (Tier 0 whole; Tiers 1–4 tiled)",
        ha="center", va="center", fontsize=6.7, fontweight="bold", color=PALETTE["loup"], zorder=2,
    )

    # Export -> Stage 1 orthogonal elbow
    poly_arrow(
        ax_a,
        [(0.207, 0.445), (0.232, 0.445), (0.232, 0.630), (0.262, 0.630)],
        color=PALETTE["loup"], lw=1.2, ms=8.0,
    )

    # Col 2: Stage 1 + Conditional Rebuild (x = 0.266..0.454, w = 0.188)
    rounded_box(
        ax_a, 0.266, 0.475, 0.188, 0.305,
        "1. First Half-Step",
        "Verlet / Langevin /\nBAOAB / CSVR / NHC\nGJF-NPT / MTK / opt\nVerlet skin (s/2)",
        fc="#FFFFFF", ec=PALETTE["loup"], lw=0.95,
        title_fs=7.1, body_fs=6.5, title_y=0.86, body_y=0.40, linespacing=1.20,
    )
    rounded_box(
        ax_a, 0.266, 0.044, 0.188, 0.315,
        "CSR Rebuild",
        "CUDA Graph branch\nLane-group binning\nAdaptive skin margin",
        fc=PALETTE["vermilion_light"], ec=PALETTE["vermilion"], lw=0.95,
        title_color=PALETTE["vermilion"], body_color=PALETTE["navy"],
        title_fs=7.1, body_fs=6.5, title_y=0.82, body_y=0.38, linespacing=1.22,
    )
    solid_arrow(ax_a, (0.360, 0.470), (0.360, 0.364), color=PALETTE["vermilion"], lw=1.15, ms=7.8)
    ax_a.text(
        0.370, 0.417, r"$\Delta r > s/2$",
        ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["vermilion"],
    )

    # Col 3: Stage 2 Conservative Force & Virial Pass (x = 0.488..0.758, w = 0.270)
    ax_a.add_patch(FancyBboxPatch(
        (0.488, 0.040), 0.270, 0.742,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor="#FFFFFF", edgecolor=PALETTE["loup"], linewidth=0.95, zorder=2,
    ))
    ax_a.text(
        0.623, 0.750, "2. Force & Virial Pass",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["loup"], zorder=3,
    )

    rounded_box(
        ax_a, 0.498, 0.520, 0.250, 0.195,
        "Streamed Convolutions",
        "Hermite + $Y_{\\ell m}$; no $O(E)$\nAnalytic rev.; traceless $L$=3",
        fc=PALETTE["loup_light"], ec=PALETTE["loup"], lw=0.85,
        title_color=PALETTE["navy"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.5, title_y=0.78, body_y=0.33, linespacing=1.20,
    )
    rounded_box(
        ax_a, 0.498, 0.288, 0.250, 0.192,
        "Factored Prod. & TC",
        "SR: TF32+FP16, fixed H2\nPOLAR: row-H2 ($\\ell_{\\max,x}\\leq 1$)",
        fc="#FFFFFF", ec=PALETTE["loup_mid"], lw=0.85,
        title_color=PALETTE["navy"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.5, title_y=0.78, body_y=0.33, linespacing=1.20,
    )
    rounded_box(
        ax_a, 0.498, 0.056, 0.250, 0.192,
        "SPME & FourierD3",
        "38 $\\to$ 26 FFTs (30 stress)\nExact virial; optional D3",
        fc=PALETTE["gray_card"], ec=PALETTE["cueq"], lw=0.85,
        title_color=PALETTE["navy"], body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.5, title_y=0.78, body_y=0.33, linespacing=1.20,
    )
    solid_arrow(ax_a, (0.623, 0.515), (0.623, 0.484), color=PALETTE["loup"], lw=1.0, ms=7.0)
    dashed_arrow(ax_a, (0.623, 0.283), (0.623, 0.252), color=PALETTE["slate"], lw=0.95, ls="--", ms=7.0)

    # Arrows Stage 1 -> Stage 2 and orthogonal Rebuild -> Stage 2
    solid_arrow(ax_a, (0.457, 0.630), (0.485, 0.630), color=PALETTE["loup"], lw=1.15, ms=7.6)
    poly_arrow(
        ax_a,
        [(0.457, 0.200), (0.472, 0.200), (0.472, 0.560), (0.485, 0.560)],
        color=PALETTE["vermilion"], lw=1.1, ms=7.4,
    )

    # Col 4: Stage 3 + Interfaces & I/O (x = 0.790..0.992, w = 0.202)
    rounded_box(
        ax_a, 0.790, 0.425, 0.202, 0.355,
        "3. Second Half-Step",
        "Update vel. & cell\nThermostat / barostat\nUnconditional finite\nPE & KE safety guard\n(whole & tiled MD)",
        fc="#FFFFFF", ec=PALETTE["loup"], lw=0.95,
        title_fs=6.7, body_fs=6.5, title_y=0.87, body_y=0.41, linespacing=1.18,
    )
    rounded_box(
        ax_a, 0.790, 0.044, 0.202, 0.300,
        "Interfaces & I/O",
        "Python / CLI / ASE /\nLAMMPS pair style\nZero host sync in\ncaptured step blocks",
        fc=PALETTE["gray_card"], ec=PALETTE["gray_border"], lw=0.9,
        title_fs=7.0, body_fs=6.5, title_y=0.83, body_y=0.39, linespacing=1.20,
    )
    solid_arrow(ax_a, (0.761, 0.600), (0.787, 0.600), color=PALETTE["loup"], lw=1.15, ms=7.6)
    dashed_arrow(ax_a, (0.891, 0.420), (0.891, 0.349), color=PALETTE["slate"], lw=1.0, ls="--", ms=7.6)

    # Clean top feedback route with generous headroom and single clean arrowhead
    poly_arrow(
        ax_a,
        [(0.891, 0.784), (0.891, 0.848), (0.360, 0.848), (0.360, 0.785)],
        color=PALETTE["loup"], lw=1.15, ms=7.8,
    )
    ax_a.text(
        0.623, 0.848, r"next step ($t \to t + \Delta t$)",
        ha="center", va="center", fontsize=6.7, fontweight="bold", color=PALETTE["loup"],
        bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["loup_pale"], ec="none"), zorder=6,
    )

    # =========================================================================
    # PANEL B (Left) & PANEL C (Right)
    # =========================================================================
    gs_b = gs[1].subgridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.06)

    # --- PANEL B: Automatic Five-Tier Capacity Planner ---
    ax_b = fig.add_subplot(gs_b[0])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    panel_title(
        ax_b, "b", "Automatic five-tier capacity planner",
        x_letter_pt=0.0, x_title_pt=12.5, y_pt=3.0, title_fs=8.5,
    )

    tiers = [
        ("Tier 0: Whole-Cell GPU",
         "CUDA-graph MD; peak speed; all state in VRAM",
         PALETTE["loup"], PALETTE["loup_light"], PALETTE["loup"]),
        ("Tier 1: Folded Plain Device Tiling",
         "Tried first when folded; device $\\to$ host lists",
         "#3172AF", "#EDF4FB", PALETTE["navy"]),
        ("Tier 2: Device Wavefront Pool",
         "$L = 2$ SR, $N \\geq 2^{20}$; $O(N^{2/3})$ pool in VRAM",
         PALETTE["loup_mid"], PALETTE["loup_pale"], PALETTE["navy"]),
        ("Tier 3: Plain Aliased Host-State",
         "Before host wf; 4-slot ring + pinned RAM",
         PALETTE["symxl"], PALETTE["gray_card"], PALETTE["navy"]),
        ("Tier 4: Host Wavefront Pool",
         "Best-fit blocks + slack-1 ring; $10^7+$ atoms",
         PALETTE["cueq"], "#FFFFFF", PALETTE["navy"]),
    ]

    y_top = 0.808
    dy = 0.193
    h_box = 0.156
    for idx, (t_name, t_desc, accent, fc, tc) in enumerate(tiers):
        y0 = y_top - idx * dy
        x0 = 0.086 + idx * 0.014
        w_box = 0.906 - idx * 0.014
        rounded_box(
            ax_b, x0, y0, w_box, h_box,
            t_name, t_desc,
            fc=fc, ec=accent, lw=0.95,
            title_color=tc, body_color=PALETTE["slate"],
            title_fs=7.2, body_fs=6.5, radius=0.014,
            ha="left", title_ha="left", pad_x=0.032,
            title_y=0.69, body_y=0.28,
        )
        ax_b.add_patch(Rectangle(
            (x0 + 0.002, y0 + 0.014), 0.014, h_box - 0.028,
            facecolor=accent, edgecolor="none", zorder=4,
        ))

    solid_arrow(ax_b, (0.044, 0.945), (0.044, 0.045), color=PALETTE["slate"], lw=1.05, ms=8.0)
    ax_b.text(
        0.015, 0.495, "Increasing system size $N$",
        rotation=90, ha="center", va="center", fontsize=6.9, color=PALETTE["slate"],
    )

    # --- PANEL C: Wavefront Lifetime & Occupied-Span Axis Screen ---
    ax_c = fig.add_subplot(gs_b[1])
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.axis("off")

    panel_title(
        ax_c, "c", "Wavefront lifetime and axis screening",
        x_letter_pt=0.0, x_title_pt=12.5, y_pt=3.0, title_fs=8.5,
    )

    # Top card: 3-Sweep vs Wavefront (y = 0.460..0.968)
    ax_c.add_patch(FancyBboxPatch(
        (0.010, 0.460), 0.982, 0.508,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor="#FFFFFF", edgecolor=PALETTE["gray_border"], linewidth=0.9, zorder=1,
    ))

    # Sub-grid left: 3-Sweep O(N)
    ax_c.text(0.248, 0.922, r"3-Sweep Tiling: $O(N)$", ha="center", va="center",
              fontsize=7.2, fontweight="bold", color=PALETTE["vermilion"])
    n_planes = 10
    gx0, gy0, gw, gh = 0.040, 0.625, 0.415, 0.245
    pw = gw / n_planes
    for p in range(n_planes):
        ax_c.add_patch(Rectangle(
            (gx0 + p * pw + 0.003, gy0), pw - 0.006, gh,
            facecolor=PALETTE["vermilion_light"], edgecolor=PALETTE["vermilion"], linewidth=0.7, zorder=2,
        ))
    ax_c.text(0.248, 0.535, "All $N$ layer-1 rows live\nacross all 3 sweeps",
              ha="center", va="center", fontsize=6.5, color=PALETTE["slate"], linespacing=1.22)

    # Divider
    ax_c.plot([0.488, 0.488], [0.485, 0.945], color=PALETTE["gray_border"], lw=0.75, ls=":", zorder=2)

    # Sub-grid right: Wavefront O(N^{2/3})
    ax_c.text(0.738, 0.922, r"Wavefront: $O(N^{2/3})$", ha="center", va="center",
              fontsize=7.2, fontweight="bold", color=PALETTE["loup"])
    gx1 = 0.525
    plane_styles = [
        (PALETTE["cueq"],      PALETTE["navy"],  "-"),   # 0: periodic seam
        (PALETTE["gray_bg"],   PALETTE["symxl"], "-"),   # 1: freed
        (PALETTE["gray_bg"],   PALETTE["symxl"], "-"),   # 2: freed
        (PALETTE["loup_soft"], PALETTE["loup"],  "-"),   # 3: halo
        (PALETTE["loup"],      "#0E3963",        "-"),   # 4: active visit
        (PALETTE["loup_soft"], PALETTE["loup"],  "-"),   # 5: halo
        ("#FFFFFF",            PALETTE["symxl"], "--"),  # 6: unbuilt
        ("#FFFFFF",            PALETTE["symxl"], "--"),  # 7: unbuilt
        ("#FFFFFF",            PALETTE["symxl"], "--"),  # 8: unbuilt
        (PALETTE["cueq"],      PALETTE["navy"],  "-"),   # 9: periodic seam
    ]
    for p, (fc, ec, ls) in enumerate(plane_styles):
        ax_c.add_patch(Rectangle(
            (gx1 + p * pw + 0.003, gy0), pw - 0.006, gh,
            facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=0.75, zorder=2,
        ))

    # Airy 5-item legend below right grid (zero crowding)
    sw_w, sw_h = 0.022, 0.030
    leg_items = [
        (0.510, 0.562, PALETTE["loup"],      "#0E3963",        "-",  "active"),
        (0.685, 0.562, PALETTE["loup_soft"], PALETTE["loup"],  "-",  "halo"),
        (0.835, 0.562, PALETTE["cueq"],      PALETTE["navy"],  "-",  "seam"),
        (0.510, 0.502, PALETTE["gray_bg"],   PALETTE["symxl"], "-",  "freed"),
        (0.685, 0.502, "#FFFFFF",            PALETTE["symxl"], "--", "unbuilt"),
    ]
    for lx, ly, lfc, lec, lls, ltxt in leg_items:
        ax_c.add_patch(Rectangle(
            (lx, ly - sw_h * 0.5), sw_w, sw_h,
            fc=lfc, ec=lec, ls=lls, lw=0.65, zorder=3,
        ))
        ax_c.text(lx + sw_w + 0.010, ly, ltxt, ha="left", va="center",
                  fontsize=6.5, color=PALETTE["navy"])

    # Bottom card: Periodic Occupied-Span Axis Screen (y = 0.018..0.418 — generous vertical room!)
    ax_c.add_patch(FancyBboxPatch(
        (0.010, 0.018), 0.982, 0.400,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor=PALETTE["loup_pale"], edgecolor=PALETTE["loup_mid"], linewidth=0.95, zorder=1,
    ))
    ax_c.text(
        0.036, 0.376, "Periodic Occupied-Span Axis Screen",
        ha="left", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["loup"],
    )

    # Vacuum slab bar diagram with well-separated top (L - S) and bottom (L) brackets
    bx0, by0, bw, bh = 0.038, 0.135, 0.400, 0.115
    slab_w = 0.068
    ax_c.add_patch(Rectangle((bx0, by0), bw, bh, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.8, ls="--", zorder=2))
    ax_c.add_patch(Rectangle((bx0, by0), slab_w, bh, fc=PALETTE["loup"], ec="none", alpha=0.92, zorder=3))
    ax_c.add_patch(Rectangle((bx0 + bw - slab_w, by0), slab_w, bh, fc=PALETTE["loup"], ec="none", alpha=0.92, zorder=3))
    ax_c.text(bx0 + bw * 0.5, by0 + bh * 0.5, "largest gap\n(vacuum)", ha="center", va="center",
              fontsize=6.5, color=PALETTE["slate"], style="italic", linespacing=1.1, zorder=4)

    draw_bracket(ax_c, bx0 + slab_w, bx0 + bw - slab_w, by0 + bh + 0.022, 0.014,
                 r"gap $= L - S$", above=True, color=PALETTE["loup"], fs=6.5)
    draw_bracket(ax_c, bx0, bx0 + bw, by0 - 0.022, 0.014,
                 r"periodic box $L$", above=False, color=PALETTE["slate"], fs=6.5)

    # Formula pill + left-aligned concise explanation (100% inside right half of card)
    ax_c.text(
        0.474, 0.288, r"$S = L - \max_j (x_{j+1} - x_j)$",
        ha="left", va="center", fontsize=6.5, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec=PALETTE["loup_mid"], lw=0.75), zorder=4,
    )
    ax_c.text(
        0.474, 0.132,
        "Align largest span $S$ with\nsweep axis 0 before tiling\nto avoid VRAM blowup",
        ha="left", va="center", fontsize=6.5, color=PALETTE["navy"], linespacing=1.20,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_fig1()
