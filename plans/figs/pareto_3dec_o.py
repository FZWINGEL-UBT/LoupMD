"""Loup-T Verified Pareto Frontier — Exact Force-Only AND True 300-Step Whole-MD (4 Dec 2026, through Modal rounds ws23 & ws24).
100% ACTUAL MEASURED B200 & A100-80GB timings (2 opposite-order passes, <= 0.31% drift, FP64 NVE |dE| <= 0.015 meV/at).

Panels:
  1. SrTiO3 on NVIDIA B200 (320,000 atoms): True Whole-MD frontier (solid, 600K NVE skin 2.0/0.45/0.25) vs Exact Force-Only (dashed),
     plus faint ws19 reference frontier showing the massive ws19 -> ws23/ws24 leap (NEW L=1 +dir+quad s22n36 18.39 @ 2.17 ns,
     s22n37 15.97 @ 2.67 ns, s21n20 38.28 @ 0.85 / 1.14 ns, s14n12 10.44 @ 2.36 / 2.74 ns, s12b09 7.44 @ 3.20 / 3.90 ns!).
  2. SrTiO3 on NVIDIA A100-80GB (320,000 atoms): explicit A100-SXM4-80GB (ws23, 400W) + labeled A100-80GB-PCIe (ws24, 300W)
     + faint V17 same-SKU SXM4-80GB reference crosses. TWO < 20 meV/A models beat 5.0 ns whole-MD: s22n12 (19.57 @ 4.76 SXM4) & s22n36 (18.39 @ 4.94 even on 300W PCIe!).
  3. Top: Water (< 34.0 meV/A bar, 331,776 atoms, 300K NVE skin 2.50/0.85/0.40) on B200 (+ A100-80GB callouts) vs ws19 reference:
     NEW Fused-Tail rc2=4.5/4.8 champions s22n03w (32.48 @ 3.66 / A80 7.74), s22n40w (31.60 @ 3.83 / PCIe 8.01), s22n02w (31.08 @ 3.92 / A80 8.29),
     s20n06w (30.81 @ 4.09), s20n41w (29.30 @ 4.47), s15n08w (27.36 @ 5.02 / A80 10.62), s15n42w (25.90 @ 6.14 / A80 14.36).
  4. Bottom: True Whole-MD B200 Component Anatomy (exact, skin, integ, rebuilds, graph/sync) across STO & Water champions (vs V19 Water baseline).

Run: python plans/figs/pareto_3dec_o.py (writes plans/figs/pareto_3dec_o.png).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, GRAY, RED, PURPLE, TEAL, GOLD = (
    "#1d6fd0", "#ea6526", "#16967f", "#8e8d87", "#c23b22", "#7c3aed", "#0e7490", "#b45309"
)
INK, INK2, GRID, SURF = "#0b0b0b", "#4c4b47", "#e6e5e1", "#fcfcfb"
IDEAL, MUST, WATER_BAR = 20.0, 40.0, 34.0

# 100% MEASURED SrTiO3 B200 (N=320,000, 300-step 600K NVE, skin 2.0/0.45/0.25)
# (id, valid_F, exact_b200, whole_b200, kind)
STO_B200_MD = [
    ("s21n20",  38.28, 0.850, 1.136, "2L_nol0"),  # ws23: L=1 DIET NO-L0 H2=8
    ("s14n13",  37.43, 0.910, 1.186, "2L_nol0"),  # ws23: L=1 DIET NO-L0 H2=16
    ("s20n16",  28.06, 1.382, 1.681, "2L_nol0"),  # ws23: L=2 DIET NO-L0 36/34
    ("s21n22",  23.71, 1.442, 1.827, "2L_nol0"),  # ws23: L=2 DIET NO-L0 38/36
    ("s20n38",  22.09, 1.499, 1.869, "2L_dir"),   # ws23: L=1 DIET dir 35/33
    ("s22n35",  20.73, 1.626, 2.086, "2L_dq"),    # ws24: L=1 DIET +dir+quad 33/32 (ZERO l0vec)
    ("s22n36",  18.39, 1.729, 2.165, "2L_dq"),    # ws24: L=1 DIET +dir+quad 35/33 (NEW <20 CHAMP!)
    ("s22n21",  19.15, 1.778, 2.232, "2L_v1q"),   # ws23: L=1 DIET v1q 33/32
    ("s22n12",  19.57, 1.830, 2.267, "2L_dir"),   # ws23: L=1 C=16 dir 36/34
    ("s22n16",  17.05, 1.890, 2.321, "2L_v1q"),   # ws23: L=1 DIET v1q 35/33
    ("s21n18",  17.07, 1.855, 2.400, "2L_nol0"),  # ws23: L=2 C=16 NO-L0 42/40
    ("s22n25",  16.23, 2.041, 2.657, "2L_v1q"),   # ws23: L=1 DIET v1q 36/34 r0=4.5
    ("s22n37",  15.97, 2.213, 2.668, "2L_dq"),    # ws24: L=1 C=16 +dir+quad 35/33 (ZERO l0vec)
    ("s22n14",  15.85, 2.241, 2.678, "2L_v1q"),   # ws23: L=1 C=16 v1q 35/33
    ("s22n42",  13.04, 2.355, 2.777, "2L_dq"),    # ws24: L=2 DIET +dir+quad 35/33
    ("s14n12",  10.44, 2.362, 2.744, "2L_tl"),    # ws23 exact / ws24 whole: L=2 C=16 dir 35/33
    ("s12b12",   8.16, 2.728, 3.377, "2L_tl"),    # ws23: L=2 C=16 dir 38/36 r0=4.5
    ("s12b09",   7.44, 3.201, 3.899, "2L_tl"),    # ws24: L=2 C=16 dir 40/38 r0=5.5
    ("s19n12",   7.07, 6.793, 7.873, "1L_sb2"),   # ws19 ref: Pure-1L Sweep B c2_v2
    ("s18n07",   6.92, 7.210, 8.750, "1L_sb2"),   # ws19 ref: Pure-1L Sweep B world record!
]

# ws19 B200 whole-MD reference frontier (to visually show ws19 -> ws23/ws24 Pareto jump!)
STO_B200_WS19 = [
    (1.237, 37.43), (2.289, 29.39), (2.903, 24.41), (2.928, 20.01),
    (2.807, 10.44), (4.191, 9.90),  (5.448, 9.34),  (7.492, 8.50),
    (7.873, 7.07),  (8.750, 6.92),
]

# 100% MEASURED SrTiO3 A100-80GB: explicit SKU tagged ("SXM4" = ws23 400W A100-SXM4-80GB, "PCIe" = ws24 300W A100-80GB-PCIe)
# (id, valid_F, exact_a80, whole_a80, kind, sku)
STO_A80_MD = [
    ("s21n20",  38.28,  1.938,  2.548, "2L_nol0", "SXM4"),
    ("s14n13",  37.43,  1.947,  2.564, "2L_nol0", "SXM4"),
    ("s20n16",  28.06,  2.899,  3.550, "2L_nol0", "SXM4"),
    ("s21n22",  23.71,  3.034,  3.861, "2L_nol0", "SXM4"),
    ("s20n38",  22.09,  3.181,  4.029, "2L_dir",  "SXM4"),
    ("s22n35",  20.73,  3.736,  4.796, "2L_dq",   "PCIe"),
    ("s22n12",  19.57,  3.824,  4.763, "2L_dir",  "SXM4"),  # <5.0 ns SXM4!
    ("s22n36",  18.39,  3.952,  4.940, "2L_dq",   "PCIe"),  # <5.0 ns EVEN ON 300W PCIe!!
    ("s21n18",  17.07,  3.880,  5.089, "2L_nol0", "SXM4"),
    ("s22n21",  19.15,  4.106,  5.150, "2L_v1q",  "SXM4"),
    ("s22n16",  17.05,  4.339,  5.295, "2L_v1q",  "SXM4"),
    ("s22n37",  15.97,  4.770,  5.793, "2L_dq",   "PCIe"),  # beats s22n14 SXM4 even on PCIe!
    ("s22n14",  15.85,  4.949,  5.895, "2L_v1q",  "SXM4"),
    ("s14n12",  10.44,  5.131,  6.005, "2L_tl",   "SXM4"),
    ("s12b12",   8.16,  5.970,  7.554, "2L_tl",   "SXM4"),
    ("s12b09",   7.44,  7.056,  8.630, "2L_tl",   "SXM4"),  # ws21 same-SKU SXM4-80GB (ws24 PCIe: 7.336/8.960)
    ("s19n12",   7.07, 15.517, 17.661, "1L_sb2",  "SXM4"),  # ws19 SXM4-80GB ref
    ("s18n07",   6.92, 16.880, 20.184, "1L_sb2",  "SXM4"),  # ws19 SXM4-80GB ref
]

# V17 same-SKU A100-SXM4-80GB whole-MD reference crosses
STO_A80_V17_WHOLE = [
    (3.182, 37.43), (6.823, 10.44), (10.123, 9.90),
]

# 100% MEASURED Water B200 & A100-80GB (N=331,776, 300-step 300K NVE, skin 2.50/0.85/0.40)
# (id, valid_F, exact_b200, whole_b200, whole_a80, sku_a80, kind)
WAT_B200_MD = [
    ("s12b06w", 33.26, 2.308, 3.534,  7.334, "SXM4", "1L_b2p"),  # ws23
    ("s22n03w", 32.48, 2.577, 3.659,  7.735, "SXM4", "2L_b2r"),  # ws23: rc2=4.5 FT H2=0
    ("s20n08w", 32.62, 2.589, 3.753,  7.996, "SXM4", "2L_b2r"),  # ws23: DIET rc2=4.8 FT
    ("s22n40w", 31.60, 2.738, 3.825,  8.009, "PCIe", "2L_b2r"),  # ws24: NEW rc2=4.5 FT H2=16!!
    ("s22n02w", 31.08, 2.745, 3.921,  8.292, "SXM4", "2L_b2r"),  # ws23: rc2=4.8 FT H2=0
    ("s20n06w", 30.81, 2.880, 4.086,  8.562, "SXM4", "2L_b2r"),  # ws23: rc2=4.8 FT H2=16
    ("s16n18w", 31.90, 2.817, 4.276,  9.351, "SXM4", "2L_b2r"),  # ws23: baseline DIET non-FT
    ("s20n41w", 29.30, 3.187, 4.467,  9.408, "SXM4", "2L_b2r"),  # ws23: 36/50 FT
    ("s15n08w", 27.36, 3.567, 5.017, 10.618, "SXM4", "2L_b2r"),  # ws23: 36/55 champ
    ("s15n42w", 25.90, 4.368, 6.143, 14.356, "PCIe", "2L_b2r"),  # ws23 B200 / ws24 PCIe (14.373 SXM4)
]

# ws19 Water B200 whole-MD reference frontier
WAT_B200_WS19 = [
    (3.621, 33.26), (4.577, 31.90), (5.364, 27.36),
]


def front(pts):
    out, best = [], float("inf")
    for c, e in sorted(pts):
        if e < best:
            out.append((c, e))
            best = e
    return out


def stairs(ax, fr, **kw):
    xs, ys = [], []
    for i, (c, e) in enumerate(fr):
        if i:
            xs.append(c); ys.append(fr[i - 1][1])
        xs.append(c); ys.append(e)
    ax.plot(xs, ys, **kw)


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.4)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def scatter_kind(ax, x, y, kind, hollow=False):
    cfg = {
        "2L_tl":   (RED,    "*", 175),
        "2L_nol0": (BLUE,   "^",  92),
        "2L_dir":  (TEAL,   "s",  76),
        "2L_dq":   (GREEN,  "D",  95),
        "2L_v1q":  (GOLD,   "v",  82),
        "1L_sb2":  (PURPLE, "P", 100),
        "2L_b2r":  (ORANGE, "D",  86),
        "1L_b2p":  (GREEN,  "o",  95),
    }
    col, mk, sz = cfg[kind]
    if hollow:
        ax.scatter([x], [y], s=sz * 0.48, marker=mk, facecolors="none", edgecolors=col, lw=1.05, alpha=0.55, zorder=5)
    else:
        ax.scatter([x], [y], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.05, zorder=8 if kind in ("2L_tl", "2L_dq") else 7)


fig = plt.figure(figsize=(24.4, 10.6), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.26, 1.24, 1.15], height_ratios=[1.05, 1.05], hspace=0.42, wspace=0.21)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 — V23/V24 WHOLE-MD (solid) vs EXACT (dashed) vs WS19
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.55, 6.2), 0.45, MUST - 6.2, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

stairs(ax, front(STO_B200_WS19), color="#d0c8be", lw=1.8, ls=":", zorder=2)
stairs(ax, front([(f, vf) for _, vf, f, _, _ in STO_B200_MD]), color=GRAY, lw=1.45, ls="--", zorder=3)
stairs(ax, front([(w, vf) for _, vf, _, w, _ in STO_B200_MD]), color=INK, lw=2.5, zorder=4)

for nm, vf, f_ns, w_ns, kind in STO_B200_MD:
    ax.plot([f_ns, w_ns], [vf, vf], color=GRAY, lw=0.70, alpha=0.40, zorder=3)
    scatter_kind(ax, f_ns, vf, kind, hollow=True)
    scatter_kind(ax, w_ns, vf, kind, hollow=False)

ANN_B = [
    ("s21n20 (NO-L0 H2=8): 38.3\n0.85 force / 1.14 whole!",      (1.136, 38.28), (1.92, 44.8), "left", BLUE,   True),
    ("s14n13 (NO-L0): 37.4 @ 0.91/1.19",                           (1.186, 37.43), (2.25, 37.5), "left", BLUE,   False),
    ("s20n16 (L2 NO-L0): 28.1 @ 1.68",                             (1.681, 28.06), (2.65, 29.8), "left", BLUE,   True),
    ("s21n22 (L2 NO-L0): 23.7 @ 1.83",                             (1.827, 23.71), (2.90, 25.0), "left", BLUE,   False),
    ("s20n38 (L1 dir): 22.1 @ 1.87",                               (1.869, 22.09), (3.15, 22.3), "left", TEAL,   False),
    ("s22n35 (L1 +dir+quad): 20.7 @ 2.09",                         (2.086, 20.73), (3.65, 20.4), "left", GREEN,  False),
    ("s22n36 (NEW <20 CHAMP! L1 +dir+quad):\n18.39 @ 1.73 force / 2.17 whole!", (2.165, 18.39), (3.85, 17.6), "left", GREEN, True),
    ("s22n16 (L1 v1q): 17.05 @ 1.89/2.32",                         (2.321, 17.05), (4.20, 15.2), "left", GOLD,   True),
    ("s22n37 (L1 C16 +dir+quad):\n15.97 @ 2.21 / 2.67 whole",      (2.668, 15.97), (4.55, 13.4), "left", GREEN,  True),
    ("s22n42 (L2 DIET dq): 13.04 @ 2.78",                          (2.777, 13.04), (4.65, 11.7), "left", GREEN,  False),
    ("s14n12 (2L TL CHAMP!):\n10.44 @ 2.36 / 2.74 whole!",         (2.744, 10.44), (0.58, 11.9), "left", RED,    True),
    ("s12b12 (2L TL):\n8.16 @ 2.73 / 3.38 whole!",                 (3.377,  8.16), (0.58,  9.35),"left", RED,    True),
    ("s12b09 (2L TL <8 REC!):\n7.44 @ 3.20 / 3.90 whole!",         (3.899,  7.44), (0.58,  7.38),"left", RED,    True),
    ("s19n12 (1L SB2, ws19):\n7.07 @ 6.79 / 7.87",                 (7.873,  7.07), (4.55,  8.05),"left", PURPLE, False),
    ("s18n07 (WORLD REC, ws19):\n6.92 @ 7.21 / 8.75",              (8.750,  6.92), (5.30,  6.38),"left", PURPLE, True),
    ("ws19 whole-MD\nreference front",                             (4.191,  9.90), (5.35, 10.1), "left", "#8c8378", False),
]
for lab, xy, xyt, ha, col, bold in ANN_B:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.4, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.70, alpha=0.68))

ax.text(4.65, 53.5,
        "V20-V24 + Wave 5/6 B200 Breakthroughs:\n"
        "• Fast <40: s21n20 0.85 force / 1.14 ns whole (-0.10 vs V18)\n"
        "• Ideal <20: L=1 +dir+quad (ZERO l0vec!) s22n36 hits\n"
        "  18.39 @ 1.73/2.17 whole (-0.76 ns vs V18 s17n04!)\n"
        "• <11 & <8: s14n12 10.44 @ 2.74, s12b12 8.16 @ 3.38,\n"
        "  s12b09 7.44 @ 3.90 whole (2x faster than 1L SB2!)\n"
        "• Physics: l0quad gives -3.6..-6.4 meV/A on L=1 (K3=0)\n"
        "  by supplying missing l=2 geometry without L=2 cost!",
        fontsize=6.3, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4fbf8", edgecolor=GREEN, lw=0.9, alpha=0.96), zorder=9)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200\n(0.85 force,\n1.14 whole)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(4, -26), textcoords="offset points", fontsize=6.9, color=GREEN, fontweight="bold")

ax.set_xlim(0.45, 9.55)
ax.set_ylim(6.05, 56.5)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 50])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — NVIDIA B200: Whole-MD (solid) vs Exact (dashed)", loc="left", fontsize=10.6, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, 300-step 600K NVE, <= 0.24% drift)", fontsize=8.3, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100-80GB — EXPLICIT SXM4-80GB (ws23) + PCIe-80GB (ws24)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.15), 4.0, MUST - 6.15, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front([(f, vf) for _, vf, f, _, _, _ in STO_A80_MD]), color=GRAY, lw=1.45, ls="--", zorder=2)
stairs(ax, front([(w, vf) for _, vf, _, w, _, _ in STO_A80_MD]), color=INK, lw=2.5, zorder=4)

for w17, vf in STO_A80_V17_WHOLE:
    ax.scatter([w17], [vf], s=48, marker="x", color=GRAY, lw=1.3, zorder=3)

for nm, vf, f_ns, w_ns, kind, sku in STO_A80_MD:
    ax.plot([f_ns, w_ns], [vf, vf], color=GRAY, lw=0.70, alpha=0.40, zorder=3)
    scatter_kind(ax, f_ns, vf, kind, hollow=True)
    scatter_kind(ax, w_ns, vf, kind, hollow=False)

ANN_A = [
    ("s21n20 (NO-L0): 38.3\n1.94 / 2.55 whole (SXM4)",                    (2.548, 38.28), (5.8,  45.5), "left", BLUE,   True),
    ("s14n13: 37.4 @ 2.56 (-0.62 vs V17!)",                                (2.564, 37.43), (6.5,  37.2), "left", BLUE,   False),
    ("s20n16 (L2 NO-L0): 28.1 @ 3.55",                                     (3.550, 28.06), (7.6,  29.5), "left", BLUE,   True),
    ("s21n22 (L2 NO-L0): 23.7 @ 3.86",                                     (3.861, 23.71), (8.2,  24.8), "left", BLUE,   False),
    ("s20n38 (L1 dir): 22.1 @ 4.03",                                       (4.029, 22.09), (8.6,  22.0), "left", TEAL,   False),
    ("s22n12 (L1 C16 dir): 19.57 @ 3.82/4.76 (SXM4!)",                     (4.763, 19.57), (9.4,  19.4), "left", TEAL,   True),
    ("s22n36 (L1 +dir+quad, <5ns EVEN ON 300W PCIe!):\n18.39 @ 3.95 force / 4.94 whole (PCIe)", (4.940, 18.39), (9.4, 16.5), "left", GREEN, True),
    ("s21n18 (L2 NO-L0): 17.07 @ 5.09 (SXM4)",                             (5.089, 17.07), (9.8,  14.1), "left", BLUE,   False),
    ("s22n37 (L1 C16 +dir+quad):\n15.97 @ 4.77 / 5.79 whole (PCIe)",       (5.793, 15.97), (10.5, 12.2), "left", GREEN,  True),
    ("s14n12 (2L TL CHAMP!):\n10.44 @ 5.13 / 6.01 whole!\n(-0.82 ns vs V17 SXM4!)", (6.005, 10.44), (1.05, 11.4), "left", RED, True),
    ("s12b12 (2L TL):\n8.16 @ 5.97 / 7.55 whole",                          (7.554,  8.16), (1.05,  8.65),"left", RED,    True),
    ("s12b09 (2L TL):\n7.44 @ 7.06 / 8.63 whole (SXM4)",                   (8.630,  7.44), (1.05,  6.95),"left", RED,    True),
    ("s19n12 (1L SB2, ws19):\n7.07 @ 17.66",                               (17.661, 7.07), (12.0,  7.75),"left", PURPLE, False),
    ("s18n07 (6.92, ws19):\n16.88 / 20.18 whole",                          (20.184, 6.92), (12.0,  6.40),"left", PURPLE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_A:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.35, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.68))

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s22n12: 19.6 @ 4.76 SXM4,\ns22n36: 18.4 @ 4.94 PCIe!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(5, -34), textcoords="offset points",
            fontsize=6.7, color=GREEN, fontweight="bold")

ax.set_xlim(0.85, 21.6)
ax.set_ylim(6.05, 56.5)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 50])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100-80GB: SXM4 (ws23) & PCIe (ws24, labeled)", loc="left", fontsize=10.4, color=INK, fontweight="bold")
ax.set_xlabel("A100-80GB ns / atom-step (320K atoms; x = V17 SXM4-80GB ref)", fontsize=8.3, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water (< 34 meV/A bar) on B200 — Whole-MD vs Exact vs WS19
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.02, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(2, 4), textcoords="offset points", fontsize=7.3, color=RED, ha="left", fontweight="bold")

stairs(ax, front(WAT_B200_WS19), color="#c8bfb4", lw=1.8, ls=":", zorder=2)
stairs(ax, front([(f, vf) for _, vf, f, _, _, _, _ in WAT_B200_MD]), color=GRAY, lw=1.4, ls="--", zorder=3)
stairs(ax, front([(w, vf) for _, vf, _, w, _, _, _ in WAT_B200_MD]), color=INK, lw=2.4, zorder=4)

for nm, vf, f_ns, w_ns, a80, sku, kind in WAT_B200_MD:
    ax.plot([f_ns, w_ns], [vf, vf], color=GRAY, lw=0.70, alpha=0.45, zorder=3)
    scatter_kind(ax, f_ns, vf, kind, hollow=True)
    scatter_kind(ax, w_ns, vf, kind, hollow=False)

ANN_W = [
    ("s12b06w (1L B2-P): 33.26\n2.31/3.53 (A80: 7.33)",               (3.534, 33.26), (4.65, 34.95), "left", GREEN,  True),
    ("s22n03w (rc2=4.5 H2=0):\n32.48 @ 2.58/3.66 (A80: 7.74!)",        (3.659, 32.48), (4.95, 33.15), "left", ORANGE, True),
    ("ws19 ref (s16n18w 4.58)",                                        (4.577, 31.90), (5.25, 32.20), "left", "#8c8378", False),
    ("s22n40w (NEW rc2=4.5 H2=16!):\n31.60 @ 2.74/3.83 (PCIe: 8.01)",  (3.825, 31.60), (5.10, 31.25), "left", RED,    True),
    ("s22n02w (rc2=4.8 H2=0):\n31.08 @ 2.75/3.92 (A80: 8.29)",         (3.921, 31.08), (5.20, 30.05), "left", ORANGE, True),
    ("s20n06w (H2=16): 30.81 @ 4.09",                                  (4.086, 30.81), (5.35, 29.05), "left", ORANGE, False),
    ("s20n41w (36/50):\n29.30 @ 4.47 (A80: 9.41)",                     (4.467, 29.30), (5.35, 28.15), "left", ORANGE, True),
    ("s15n08w (CHAMP): 27.36\n3.57/5.02 (A80: 10.62!)",                (5.017, 27.36), (2.05, 26.85), "left", ORANGE, True),
    ("s15n42w (WORLD REC!):\n25.90 @ 4.37/6.14 (A80: 14.36)",          (6.143, 25.90), (2.55, 25.55), "left", RED,    True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.0, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.68))

ax.set_xlim(1.95, 7.65)
ax.set_ylim(25.0, 35.8)
ax.set_title("Water — NVIDIA B200: Whole-MD (solid) vs Exact (dashed)", loc="left", fontsize=9.6, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (331,776 atoms, 300-step 300K NVE)", fontsize=8.1, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: True Whole-MD B200 Component Anatomy (V23/V24 vs V19!)
# =========================================================================
ax = ax_k
style(ax)
# (label, exact_force, skin_tax, integ, reb_amort, sync, total_whole)
BARS = [
    ("STO s21n20 NO-L0 (38.3)",    0.850, 0.053, 0.040, 0.123, 0.070, 1.136),
    ("STO s20n16 L2 NO-L0 (28.1)", 1.382, 0.077, 0.042, 0.129, 0.052, 1.681),
    ("STO s22n36 L1 dq (18.4!)",   1.729, 0.181, 0.042, 0.159, 0.054, 2.165),
    ("STO s22n37 C16 dq (16.0)",   2.213, 0.197, 0.041, 0.158, 0.058, 2.668),
    ("STO s14n12 2L TL (10.4!)",   2.362, 0.127, 0.042, 0.159, 0.054, 2.744),
    ("STO s12b09 2L TL (7.44!)",   3.201, 0.350, 0.042, 0.253, 0.053, 3.899),
    ("WAT s16n18w V19 ref (31.9)", 2.831, 0.683, 0.044, 0.991, 0.028, 4.577),
    ("WAT s22n03w V23 (32.5!)",    2.577, 0.439, 0.037, 0.545, 0.060, 3.659),
    ("WAT s22n40w V24 (31.6!)",    2.738, 0.445, 0.040, 0.545, 0.057, 3.825),
    ("WAT s15n08w V23 (27.4!)",    3.567, 0.612, 0.038, 0.715, 0.084, 5.017),
    ("WAT s15n42w V23 (25.9!)",    4.368, 0.859, 0.038, 0.788, 0.090, 6.143),
]
SEG_COLS = [BLUE, ORANGE, GREEN, RED, GRAY]
SEG_LABS = ["Exact force", "Skin edge tax", "Integ (0.04)", "Amort rebuilds", "Graph/sync"]
ys = list(range(len(BARS)))
for yi, (name, f0, sk, itg, reb, syn, tot) in enumerate(BARS):
    left = 0.0
    for val, col in zip([f0, sk, itg, reb, syn], SEG_COLS):
        ax.barh(yi, val, left=left, height=0.66, color=col, edgecolor=SURF, lw=0.5)
        left += val
    ax.text(left + 0.10, yi, f"{tot:.2f} ns", va="center", ha="left", fontsize=6.6, color=INK, fontweight="bold")
ax.set_yticks(ys)
ax.set_yticklabels([b[0] for b in BARS], fontsize=6.6, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 7.35)
ax.set_xlabel("B200 ns / atom-step (300-step NVE component breakdown)", fontsize=8.1, color=INK2)
ax.set_title("Whole-MD B200 Anatomy (V19 -> V23/V24: Water reb -45%, skin -35%!)", loc="left", fontsize=9.0, color=INK, fontweight="bold")
ax.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=c, label=l) for c, l in zip(SEG_COLS, SEG_LABS)],
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=6.4, ncol=2)

# Global legend & super-title
leg_handles = [
    Line2D([0], [0], color=INK, lw=2.5, label="Whole-MD Pareto (V23/V24)"),
    Line2D([0], [0], color=GRAY, lw=1.45, ls="--", label="Exact Force-Only"),
    Line2D([0], [0], color="#c8bfb4", lw=1.8, ls=":", label="ws19 Whole-MD Ref"),
    Line2D([0], [0], marker="*", color="none", markerfacecolor=RED, markersize=10, label="2L B2-V TL (C=16)"),
    Line2D([0], [0], marker="^", color="none", markerfacecolor=BLUE, markersize=7, label="2L NO-L0"),
    Line2D([0], [0], marker="D", color="none", markerfacecolor=GREEN, markersize=7, label="NEW +dir+quad (0 l0vec)"),
    Line2D([0], [0], marker="v", color="none", markerfacecolor=GOLD, markersize=7, label="L=1 l0-v1q"),
    Line2D([0], [0], marker="D", color="none", markerfacecolor=ORANGE, markersize=7, label="Water 2L B2-R"),
    Line2D([0], [0], marker="P", color="none", markerfacecolor=PURPLE, markersize=7, label="Pure-1L Sweep B (ws19)"),
]
fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
           ncol=9, frameon=False, fontsize=7.6, columnspacing=1.0, handletextpad=0.45)

fig.suptitle("Loup-T Verified Pareto Frontier — Whole-MD & Exact Force (B200 + Explicit A100-80GB, V20–V24 + Wave 5/6)",
             fontsize=13.4, fontweight="bold", color=INK, y=0.988)

out_png = os.path.join(HERE, "pareto_3dec_o.png")
fig.subplots_adjust(left=0.045, right=0.988, top=0.885, bottom=0.072)
fig.savefig(out_png, dpi=180)
print("Wrote", out_png)
