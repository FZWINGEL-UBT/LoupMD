"""Generate Fig. 1: LoupMD Architecture, Five-Tier Planner, and Wavefront Schematic.

Designed at 8.8 x 6.8 in (scales cleanly to 6.535 in A4 text width with 7-8.5 pt
effective print typography) using Okabe-Ito colorblind-safe colors.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from plot_style import PALETTE, apply_style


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
    lw: float = 1.1,
    title_color: str = PALETTE["navy"],
    body_color: str = PALETTE["slate"],
    title_fs: float = 8.4,
    body_fs: float = 7.1,
    radius: float = 0.014,
    ls: str = "-",
    zorder: int = 3,
    ha: str = "center",
    title_y: float = 0.72,
    body_y: float = 0.34,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w * 0.5 if ha == "center" else x + 0.022
    if body:
        ax.text(
            cx, y + h * title_y, title,
            ha=ha, va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )
        ax.text(
            cx, y + h * body_y, body,
            ha=ha, va="center", fontsize=body_fs,
            color=body_color, linespacing=1.25, zorder=zorder + 1,
        )
    else:
        ax.text(
            cx, y + h * 0.5, title,
            ha=ha, va="center", fontsize=title_fs, fontweight="bold",
            color=title_color, zorder=zorder + 1,
        )


def neat_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = PALETTE["loup"],
    lw: float = 1.35,
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 5,
    ms: float = 10.5,
) -> None:
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=0.55,head_width=0.32",
        mutation_scale=ms,
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)


def build_fig1(out_path: Path) -> None:
    apply_style()
    fig = plt.figure(figsize=(8.8, 6.95), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.14, 1.0], hspace=0.14)

    # =========================================================================
    # PANEL A: Zero-PyTorch Runtime & GPU-Resident CUDA-Graph MD Loop
    # =========================================================================
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")

    ax_a.text(0.002, 0.99, "a", fontsize=12.5, fontweight="bold", color=PALETTE["loup"], va="top", ha="left")
    ax_a.text(
        0.028, 0.985, "Zero-PyTorch Runtime Architecture & GPU-Resident CUDA-Graph MD Loop",
        fontsize=10.4, fontweight="bold", color=PALETTE["navy"], va="top", ha="left",
    )

    # Left container: One-Time Export
    ax_a.add_patch(FancyBboxPatch(
        (0.004, 0.03), 0.228, 0.875,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor=PALETTE["gray_bg"], edgecolor=PALETTE["gray_border"], linewidth=1.0, zorder=1,
    ))
    ax_a.text(
        0.118, 0.874, "One-Time Export (Python)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["slate"], zorder=2,
    )

    rounded_box(
        ax_a, 0.016, 0.630, 0.204, 0.200,
        "Pretrained MACE",
        "OMAT-0, MH-1, OFF24,\nOMOL-0, POLAR-1\n(unmodified weights)",
        fc="#FFFFFF", ec=PALETTE["slate"], lw=1.0,
        title_fs=8.0, body_fs=6.7, title_y=0.80, body_y=0.37,
    )
    rounded_box(
        ax_a, 0.016, 0.270, 0.204, 0.295,
        "Binary .loup Bundle",
        "• Cubic Hermite splines\n  (FP32 layer 0; 8 B deep)\n• Folded species & linear\n• Factored sym. products",
        fc=PALETTE["loup_light"], ec=PALETTE["loup"], lw=1.15,
        title_fs=8.0, body_fs=6.6, title_y=0.84, body_y=0.39,
    )
    rounded_box(
        ax_a, 0.016, 0.055, 0.204, 0.145,
        "Zero PyTorch Runtime",
        "Standalone C++/CUDA\n(+ ROCm/HIP build)",
        fc=PALETTE["loup"], ec=PALETTE["loup"], lw=1.0,
        title_color="#FFFFFF", body_color="#DCEFF4",
        title_fs=7.7, body_fs=6.6, title_y=0.72, body_y=0.30,
    )
    neat_arrow(ax_a, (0.118, 0.624), (0.118, 0.573), color=PALETTE["loup"])
    neat_arrow(ax_a, (0.118, 0.264), (0.118, 0.208), color=PALETTE["loup"], ls=":")

    # Right container: GPU-Resident MD Loop
    ax_a.add_patch(FancyBboxPatch(
        (0.256, 0.03), 0.740, 0.875,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor="#F8FBFD", edgecolor=PALETTE["loup"], linewidth=1.2, linestyle="--", zorder=1,
    ))
    ax_a.text(
        0.626, 0.874, "GPU-Resident CUDA-Graph MD Loop  (Whole-Cell Tier 0; Tiled MD in Tiers 1–4)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["loup"], zorder=2,
    )

    # Export -> GPU loop arrow
    neat_arrow(ax_a, (0.225, 0.415), (0.268, 0.610), color=PALETTE["loup"], lw=1.5)

    # Col 2: Stage 1 + Conditional Rebuild
    rounded_box(
        ax_a, 0.270, 0.495, 0.192, 0.280,
        "1. First Half-Step",
        "NVE / Langevin / BAOAB\nCSVR / NHC / GJF-NPT\nMTK / L-BFGS / FIRE\nVerlet skin check (s/2)",
        fc="#FFFFFF", ec=PALETTE["loup"], lw=1.1,
        title_fs=8.0, body_fs=6.7, title_y=0.84, body_y=0.40,
    )
    rounded_box(
        ax_a, 0.270, 0.075, 0.192, 0.280,
        "Device CSR Rebuild",
        "CUDA Graph conditional\nbranch; lane-group cell\nbinning with adaptive\ndisplacement margin",
        fc=PALETTE["amber_bg"], ec=PALETTE["symxl"], lw=1.1,
        title_color="#7A4F00", body_color=PALETTE["navy"],
        title_fs=8.0, body_fs=6.7, title_y=0.84, body_y=0.40,
    )
    neat_arrow(ax_a, (0.366, 0.488), (0.366, 0.364), color=PALETTE["vermilion"], lw=1.35)
    ax_a.text(
        0.376, 0.426, r"$\Delta r > s/2$",
        ha="left", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["vermilion"],
    )

    # Col 3: Stage 2 Conservative Force & Virial Pass
    ax_a.add_patch(FancyBboxPatch(
        (0.490, 0.065), 0.296, 0.720,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#FFFFFF", edgecolor=PALETTE["teal_mid"], linewidth=1.1, zorder=2,
    ))
    ax_a.text(
        0.638, 0.758, "2. Conservative Force & Virial Pass",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["loup"], zorder=3,
    )

    rounded_box(
        ax_a, 0.502, 0.545, 0.272, 0.180,
        "Streamed Edge Convolutions",
        "Hermite lookup + $Y_{\\ell m}$; zero $O(E)$ tensor\nAnalytic reverse + traceless rank-3 paths",
        fc=PALETTE["blue_bg"], ec=PALETTE["loup"], lw=0.95,
        title_fs=7.3, body_fs=6.3, title_y=0.77, body_y=0.33,
    )
    rounded_box(
        ax_a, 0.502, 0.312, 0.272, 0.200,
        "Factored Products & Tensor Cores",
        "Short-range: TF32+FP16 & fixed-scale H2\nPOLAR-1: dynamic row-H2 ($\\ell_{\\max,x} \\leq 1$)\nPOLAR-1-L defaults to FP32 SIMT",
        fc=PALETTE["green_bg"], ec=PALETTE["green"], lw=0.95,
        title_color="#005B42", body_color=PALETTE["navy"],
        title_fs=6.8, body_fs=6.1, title_y=0.81, body_y=0.36,
    )
    rounded_box(
        ax_a, 0.502, 0.085, 0.272, 0.195,
        "Long-Range SPME & FourierD3",
        "POLAR-1: grad+Hess cache (576 B/atom)\n38 $\\to$ 26 FFTs (30 w/ stress); exact virial\nOptional periodic DFT-D3(BJ) / FourierD3",
        fc=PALETTE["purple_bg"], ec=PALETTE["oeq"], lw=0.95,
        title_color="#6E2C52", body_color=PALETTE["navy"],
        title_fs=7.2, body_fs=6.2, title_y=0.81, body_y=0.36,
    )
    neat_arrow(ax_a, (0.638, 0.540), (0.638, 0.517), color=PALETTE["loup"], lw=1.1, ms=8.5)
    neat_arrow(ax_a, (0.638, 0.307), (0.638, 0.285), color=PALETTE["slate"], lw=1.0, ls="--", ms=8.5)

    # Arrows Stage 1 -> Stage 2 and Rebuild -> Stage 2
    neat_arrow(ax_a, (0.466, 0.635), (0.488, 0.635), color=PALETTE["loup"], lw=1.35)
    neat_arrow(ax_a, (0.466, 0.215), (0.488, 0.565), color=PALETTE["symxl"], lw=1.25, rad=-0.10)

    # Col 4: Stage 3 + Host I/O
    rounded_box(
        ax_a, 0.812, 0.425, 0.172, 0.350,
        "3. Second Half-Step",
        "Update velocities & cell\nThermostat / barostat\nUnconditional finite\nPE & KE safety guard\n(whole & tiled MD)",
        fc="#FFFFFF", ec=PALETTE["loup"], lw=1.1,
        title_fs=7.8, body_fs=6.5, title_y=0.86, body_y=0.41,
    )
    rounded_box(
        ax_a, 0.812, 0.085, 0.172, 0.255,
        "Interfaces & Output",
        "Python / CLI / ASE /\nLAMMPS pair style\nZero host sync inside\ncaptured step blocks",
        fc=PALETTE["gray_bg"], ec=PALETTE["gray_border"], lw=0.95,
        title_fs=7.7, body_fs=6.5, title_y=0.82, body_y=0.39,
    )
    neat_arrow(ax_a, (0.789, 0.600), (0.809, 0.600), color=PALETTE["loup"], lw=1.35)
    neat_arrow(ax_a, (0.898, 0.418), (0.898, 0.348), color=PALETTE["slate"], lw=1.15, ls="--")

    # Clean feedback route along top corridor (y=0.825) from Stage 3 back to Stage 1
    ax_a.plot([0.898, 0.898, 0.366, 0.366], [0.782, 0.828, 0.828, 0.790],
              color=PALETTE["loup"], lw=1.35, zorder=4)
    neat_arrow(ax_a, (0.366, 0.805), (0.366, 0.780), color=PALETTE["loup"], lw=1.35)
    ax_a.text(
        0.638, 0.828, r"next step ($t \to t + \Delta t$)",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["loup"],
        bbox=dict(boxstyle="round,pad=0.16", fc="#F8FBFD", ec="none"), zorder=6,
    )

    # =========================================================================
    # PANEL B (Left) & PANEL C (Right)
    # =========================================================================
    gs_b = gs[1].subgridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.07)

    # --- PANEL B: 5-Tier Planner ---
    ax_b = fig.add_subplot(gs_b[0])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    ax_b.text(0.002, 0.99, "b", fontsize=12.5, fontweight="bold", color=PALETTE["loup"], va="top", ha="left")
    ax_b.text(
        0.048, 0.985, "Automatic Five-Tier Capacity Planner",
        fontsize=9.8, fontweight="bold", color=PALETTE["navy"], va="top", ha="left",
    )

    tiers = [
        ("Tier 0: Whole-Cell GPU",
         "CUDA-graph MD; peak speed; all state in VRAM",
         "#004E64", "#D9EEF3", "#003B4C"),
        ("Tier 1: Folded Plain Device Tiling",
         "Tried first on device when folded; dev $\\to$ host lists",
         "#009E73", "#E8F6F1", "#006147"),
        ("Tier 2: Device Wavefront Pool",
         "$L = 2$ short-range, $N \\geq 2^{20}$; $O(N^{2/3})$ pool in VRAM",
         "#2B8CBE", "#EBF5FB", "#124F70"),
        ("Tier 3: Plain Aliased Host-State",
         "Tried before host wavefront; 4-slot ring + pinned RAM",
         "#E69F00", "#FEF7E0", "#7D5100"),
        ("Tier 4: Host Wavefront Pool",
         "Best-fit blocks + slack-1 ring; $10^7+$ atoms on 1 GPU",
         "#C84B00", "#FDF3E7", "#853000"),
    ]

    y_top = 0.765
    dy = 0.180
    h_box = 0.136
    for idx, (t_name, t_desc, ec, fc, tc) in enumerate(tiers):
        y0 = y_top - idx * dy
        x0 = 0.065 + idx * 0.018
        w_box = 0.925 - idx * 0.018
        rounded_box(
            ax_b, x0, y0, w_box, h_box,
            t_name, t_desc,
            fc=fc, ec=ec, lw=1.1,
            title_color=tc, body_color=PALETTE["navy"],
            title_fs=7.9, body_fs=6.8, radius=0.013, ha="left",
            title_y=0.69, body_y=0.28,
        )
        if idx < len(tiers) - 1:
            ax_b.plot([x0 + 0.025, x0 + 0.025], [y0 - 0.005, y0 - (dy - h_box) + 0.010],
                      color=PALETTE["slate"], lw=1.0, zorder=4)
            neat_arrow(
                ax_b,
                (x0 + 0.025, y0 - 0.004),
                (x0 + 0.025, y0 - (dy - h_box) + 0.002),
                color=PALETTE["slate"], lw=1.1, ms=8.0,
            )

    # Left vertical axis indicator
    ax_b.annotate(
        "", xy=(0.024, 0.07), xytext=(0.024, 0.87),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=PALETTE["slate"], lw=1.1),
    )
    ax_b.text(
        0.008, 0.47, "Increasing system size $N$",
        rotation=90, ha="center", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["slate"],
    )

    # --- PANEL C: Wavefront Lifetime & Occupied-Span Screen ---
    ax_c = fig.add_subplot(gs_b[1])
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.axis("off")

    ax_c.text(0.002, 0.99, "c", fontsize=12.5, fontweight="bold", color=PALETTE["loup"], va="top", ha="left")
    ax_c.text(
        0.052, 0.985, "Wavefront Lifetime & Axis Screening",
        fontsize=9.8, fontweight="bold", color=PALETTE["navy"], va="top", ha="left",
    )

    # Top card: 3-Sweep vs Wavefront
    ax_c.add_patch(FancyBboxPatch(
        (0.015, 0.385), 0.975, 0.515,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#FFFFFF", edgecolor=PALETTE["gray_border"], linewidth=1.0, zorder=1,
    ))

    # Sub-grid left: 3-Sweep O(N)
    ax_c.text(0.260, 0.858, r"3-Sweep Tiling: $O(N)$", ha="center", va="center",
              fontsize=8.0, fontweight="bold", color=PALETTE["vermilion"])
    n_planes = 10
    gx0, gy0, gw, gh = 0.055, 0.540, 0.410, 0.265
    pw = gw / n_planes
    for p in range(n_planes):
        ax_c.add_patch(Rectangle(
            (gx0 + p * pw + 0.003, gy0), pw - 0.006, gh,
            facecolor="#F9D5C2", edgecolor=PALETTE["vermilion"], linewidth=0.75, zorder=2,
        ))
    ax_c.text(0.260, 0.458, "All $N$ layer-1 rows & adjoints\nremain live across all 3 sweeps",
              ha="center", va="center", fontsize=6.7, color=PALETTE["slate"], linespacing=1.22)

    # Divider line between left and right diagrams
    ax_c.plot([0.502, 0.502], [0.415, 0.875], color=PALETTE["gray_border"], lw=0.8, ls=":", zorder=2)

    # Sub-grid right: Wavefront O(N^{2/3})
    ax_c.text(0.745, 0.858, r"Wavefront: $O(N^{2/3})$", ha="center", va="center",
              fontsize=8.0, fontweight="bold", color=PALETTE["loup"])
    gx1 = 0.540
    plane_colors = [
        ("#E69F00", "#8A5A00"),  # 0: seam
        ("#E5ECF0", "#B0BFC9"),  # 1: freed
        ("#E5ECF0", "#B0BFC9"),  # 2: freed
        ("#56B4E9", "#155D82"),  # 3: halo
        ("#004E64", "#002B38"),  # 4: visit
        ("#56B4E9", "#155D82"),  # 5: halo
        ("#FFFFFF", "#B0BFC9"),  # 6: unbuilt
        ("#FFFFFF", "#B0BFC9"),  # 7: unbuilt
        ("#FFFFFF", "#B0BFC9"),  # 8: unbuilt
        ("#E69F00", "#8A5A00"),  # 9: seam
    ]
    for p, (fc, ec) in enumerate(plane_colors):
        ax_c.add_patch(Rectangle(
            (gx1 + p * pw + 0.003, gy0), pw - 0.006, gh,
            facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=2,
        ))

    # Clean 2x2 swatch legend below right grid
    sw_w, sw_h = 0.024, 0.030
    leg_items = [
        (0.530, 0.484, "#004E64", "active visit"),
        (0.775, 0.484, "#56B4E9", "halo planes"),
        (0.530, 0.428, "#E69F00", "periodic seam"),
        (0.775, 0.428, "#E5ECF0", "freed slots"),
    ]
    for lx, ly, lfc, ltxt in leg_items:
        ax_c.add_patch(Rectangle((lx, ly - sw_h * 0.5), sw_w, sw_h,
                                 fc=lfc, ec=PALETTE["slate"], lw=0.6, zorder=3))
        ax_c.text(lx + sw_w + 0.010, ly, ltxt, ha="left", va="center",
                  fontsize=6.1, color=PALETTE["navy"])

    # Bottom card: Periodic Occupied-Span Axis Screen
    ax_c.add_patch(FancyBboxPatch(
        (0.015, 0.025), 0.975, 0.325,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=PALETTE["green_bg"], edgecolor=PALETTE["green"], linewidth=1.0, zorder=1,
    ))
    ax_c.text(
        0.042, 0.308, "Periodic Occupied-Span Axis Screen",
        ha="left", va="center", fontsize=7.8, fontweight="bold", color="#005B42",
    )

    # Vacuum slab bar diagram (left half)
    bx0, by0, bw, bh = 0.042, 0.125, 0.410, 0.120
    ax_c.add_patch(Rectangle((bx0, by0), bw, bh, fc="#FFFFFF", ec=PALETTE["slate"], lw=0.85, ls="--", zorder=2))
    ax_c.add_patch(Rectangle((bx0, by0), 0.062, bh, fc=PALETTE["green"], ec="none", alpha=0.88, zorder=3))
    ax_c.add_patch(Rectangle((bx0 + bw - 0.062, by0), 0.062, bh, fc=PALETTE["green"], ec="none", alpha=0.88, zorder=3))
    ax_c.text(bx0 + bw * 0.5, by0 + bh * 0.5, "largest gap\n(vacuum)", ha="center", va="center",
              fontsize=5.9, color=PALETTE["slate"], style="italic", linespacing=1.15, zorder=4)
    ax_c.text(bx0 + bw * 0.5, by0 - 0.046, "periodic box $L$ (origin-invariant)",
              ha="center", va="center", fontsize=6.0, color=PALETTE["slate"])

    # Formula pill + explanation (right half, zero collision)
    ax_c.text(
        0.725, 0.228, r"$S = L - \max_j (x_{j+1} - x_j)$",
        ha="center", va="center", fontsize=7.2, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec=PALETTE["green"], lw=0.75), zorder=4,
    )
    ax_c.text(
        0.488, 0.105,
        "Align largest occupied span $S$\nwith sweep axis 0 before tiling:\nprevents vacuum VRAM blowup",
        ha="left", va="center", fontsize=6.2, color=PALETTE["navy"], linespacing=1.22,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    build_fig1(Path("figures/fig1_architecture.pdf"))
