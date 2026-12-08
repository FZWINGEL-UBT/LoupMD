"""Loup-T Verified Pareto Frontier — Exact Force-Only AND True 300-Step Whole-MD (4 Dec 2026, through Modal round ws19).
100% ACTUAL MEASURED B200 & A100-SXM4-80GB timings (2 opposite-order passes, <= 0.38% drift, FP64 NVE |dE| <= 0.013 meV/at).

Panels:
  1. SrTiO3 on B200 (320,000 atoms): BOTH True Whole-MD frontier (solid, 600K NVE skin 2.0/0.45/0.25) AND Exact Force-Only frontier (dashed).
     Compares 2L B2-V TL / 2L B2-R / 1L Linear / NEW 1L Sweep A+B (V19-A/B: 6.92 meV/A world record, 7.07 same_rc1, 8.50 DIET, 9.34 C=16).
  2. SrTiO3 on A100-SXM4-80GB (320,000 atoms, explicit same-SKU A100-80GB in ws19 + ws17):
     BOTH True Whole-MD (solid) AND Exact Force-Only (dashed), highlighting V17 -> V19 same-SKU whole-MD wins (-0.53 to -0.79 ns!).
  3. Top: Water (< 34.0 meV/A bar, 331,776 atoms, 300K NVE skin 2.5/0.8/0.35) on B200: BOTH Exact Force-Only (dashed) AND Whole-MD (solid).
     Compares 1L B2-P (s12b06w: 33.26 @ 2.13 / 3.62 whole), 2L B2-R (s16n18w: 31.90 @ 2.83 / 4.58; s15n08w: 27.36 @ 3.52 / 5.36),
     and NEW Pure-1L Sweep B (s19n09w 33.39, s19n13w 32.76, s19n14w 30.71 @ 8.32 / 11.07).
  4. Bottom: True Whole-MD B200 Breakdown (exact force, skin tax, integration, amortized rebuilds, graph/sync) across STO & Water champions.

Run: python3 plans/figs/pareto_3dec_n.py (writes plans/figs/pareto_3dec_n.png).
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

# 100% MEASURED SrTiO3 B200 Whole-MD + Exact Force (ws18 & ws19, N=320,000, 300-step 600K NVE, skin 2.0/0.45/0.25)
# (id, valid_F, exact_b200, whole_b200, kind)
STO_B200_MD = [
    ("s14n13",  37.43, 0.913, 1.237, "2L_tl"),    # ws18 (ws19: 0.926 / 1.243)
    ("s19n05",  29.39, 1.763, 2.289, "1L_sb"),    # ws19: 1L L=1 DIET Sweep B r0=4.0 rc1=3.3
    ("s18n21",  24.41, 2.142, 2.903, "1L_sb"),    # ws19: 1L L=1 DIET Sweep B r0=4.5 rc1=3.3
    ("s17n04",  20.01, 2.197, 2.928, "1L_lin"),   # ws18: 1L L=1 linear spn1+vec1+quad
    ("s19n01",  19.75, 2.635, 3.536, "1L_sb"),    # ws19: 1L L=1 DIET Sweep B r0=5.5
    ("s15n21",  18.03, 2.299, 3.137, "2L_b2r"),   # ws18: 2L L=1 NO-L0 B2-R DIET
    ("s19n02",  18.00, 2.821, 3.720, "1L_sb"),    # ws19: 1L L=1 C=16 Sweep B r0=5.5
    ("s17n05",  17.64, 2.381, 3.107, "1L_lin"),   # ws18: 1L L=1 C=16 linear spn1+vec1+quad
    ("s19n04",  14.10, 3.704, 4.497, "1L_sb"),    # ws19: 1L L=2 DIET Sweep B r0=4.5 rc1=3.3
    ("s17n15",  13.49, 2.707, 3.495, "2L_b2r"),   # ws18: 2L L=2 NO-L0 B2-R DIET rc1=3.3
    ("s18n19",  11.92, 4.036, 4.938, "1L_sb"),    # ws19: 1L L=2 DIET Sweep B r0=5.5 rc1=3.3
    ("s17n01",  11.90, 3.324, 3.999, "1L_lin"),   # ws18: 1L L=2 C=16 linear spn1+vec1
    ("s18n18",  11.00, 4.264, 5.211, "1L_sb"),    # ws19: 1L L=2 DIET Sweep B r0=5.5 rc1=3.6
    ("s14n12",  10.44, 2.393, 2.807, "2L_tl"),    # ws18 (ws19: 2.460 / 2.879)
    ("s16n07",   9.90, 3.511, 4.191, "2L_tl"),    # ws18 (ws19: 3.668 / 4.347)
    ("s19n03",   9.34, 4.466, 5.448, "1L_sb"),    # ws19: 1L L=2 C=16 Sweep B c1_v1
    ("s19n11",   8.50, 6.412, 7.492, "1L_sb2"),   # ws19: 1L L=2 DIET Sweep B c2_v2
    ("s19n12",   7.07, 6.793, 7.873, "1L_sb2"),   # ws19: 1L L=2 C=16 Sweep B c2_v2 same_rc1
    ("s18n07",   6.92, 7.210, 8.750, "1L_sb2"),   # ws19: 1L L=2 C=16 Sweep B c2_v2 r0b=4.0 (WORLD RECORD!)
]

# Additional exact force-only B200 frontier points (ws14/ws15, exact cutoff, no whole-MD yet)
STO_B200_FORCE_REF = [
    (0.913, 37.43), (0.937, 35.32), (1.019, 32.11), (1.048, 30.30), (1.378, 20.80),
    (1.519, 18.86), (1.833, 17.55), (2.048, 11.89), (2.140, 10.44), (2.224, 9.76),
    (2.288, 9.21),  (2.361, 8.64),  (2.460, 8.16),  (2.675, 7.65),  (2.878, 7.44),
    (6.793, 7.07),  (7.210, 6.92),
]

# 100% MEASURED SrTiO3 on EXPLICIT SAME-SKU NVIDIA A100-SXM4-80GB (ws19; plus ws17 V17 reference)
# (id, valid_F, exact_a80, whole_a80, kind)
STO_A80_MD = [
    ("s14n13",  37.43,  2.029,  2.653, "2L_tl"),   # ws19 A100-80GB (V17 A100-80GB was 3.182 -> -0.529 ns!)
    ("s19n05",  29.39,  3.872,  4.923, "1L_sb"),   # ws19 A100-80GB (under 5.0 ns whole-MD!)
    ("s18n21",  24.41,  4.693,  6.215, "1L_sb"),
    ("s19n01",  19.75,  5.736,  7.519, "1L_sb"),
    ("s15n21",  18.03,  5.457,  7.347, "2L_b2r"),  # ws17 A100-80GB (V18 A100-40GB improved to 6.823!)
    ("s19n02",  18.00,  6.211,  8.017, "1L_sb"),
    ("s19n04",  14.10,  8.245,  9.884, "1L_sb"),
    ("s17n15",  13.49,  6.364,  8.151, "2L_b2r"),  # ws17 A100-80GB (V18 A100-40GB improved to 7.714!)
    ("s18n19",  11.92,  8.994, 10.855, "1L_sb"),
    ("s18n18",  11.00,  9.525, 11.441, "1L_sb"),
    ("s14n12",  10.44,  5.336,  6.245, "2L_tl"),   # ws19 A100-80GB (V17 A100-80GB was 6.823 -> -0.578 ns!)
    ("s16n07",   9.90,  7.906,  9.331, "2L_tl"),   # ws19 A100-80GB (V17 A100-80GB was 10.123 -> -0.792 ns!)
    ("s19n03",   9.34, 10.026, 11.957, "1L_sb"),
    ("s19n11",   8.50, 14.355, 16.490, "1L_sb2"),
    ("s19n12",   7.07, 15.517, 17.661, "1L_sb2"),
    ("s18n07",   6.92, 16.880, 20.184, "1L_sb2"),
]

# V17 same-SKU A100-SXM4-80GB whole-MD front (to show V17 -> V19 whole-MD progress!)
STO_A80_V17_WHOLE = [
    (3.182, 37.43), (6.823, 10.44), (10.123, 9.90),
]

# 100% MEASURED Water B200 & A100-SXM4-80GB (331,776 atoms, 300-step 300K NVE, skin 2.5/0.8/0.35)
# (id, valid_F, exact_b200, whole_b200, whole_a80, kind)
WAT_B200_MD = [
    ("s12b06w", 33.26, 2.126,  3.621,  7.520, "1L_b2p"),  # ws19
    ("s15n37w", 33.91, 2.313,  3.937,   None, "2L_b2r"),  # ws18
    ("s16n18w", 31.90, 2.831,  4.577,  9.784, "2L_b2r"),  # ws19
    ("s16n16w", 31.27, 2.796,  4.585,   None, "2L_b2r"),  # ws18
    ("s15n08w", 27.36, 3.520,  5.364, 11.285, "2L_b2r"),  # ws19
    ("s19n09w", 33.39, 7.140,  9.829, 22.465, "1L_sb2"),  # ws19: pure 1L Sweep B rc1=3.3 c2_v2
    ("s19n13w", 32.76, 7.796, 11.236, 26.247, "1L_sb2"),  # ws19: pure 1L Sweep B r0b=3.6 rc1=3.3
    ("s19n14w", 30.71, 8.315, 11.069, 25.383, "1L_sb2"),  # ws19: pure 1L Sweep B r0b=rc1=3.6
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
        "2L_tl":  (RED,    "*", 170),
        "2L_b2r": (ORANGE, "D", 82),
        "1L_lin": (TEAL,   "s", 78),
        "1L_sb":  (BLUE,   "^", 88),
        "1L_sb2": (PURPLE, "P", 102),
        "1L_b2p": (GREEN,  "o", 95),
    }
    col, mk, sz = cfg[kind]
    if hollow:
        ax.scatter([x], [y], s=sz * 0.52, marker=mk, facecolors="none", edgecolors=col, lw=1.1, alpha=0.60, zorder=5)
    else:
        ax.scatter([x], [y], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.1, zorder=8 if kind in ("2L_tl", "1L_sb2") else 7)


fig = plt.figure(figsize=(23.8, 10.2), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.28, 1.22, 1.12], height_ratios=[1.05, 1.05], hspace=0.42, wspace=0.22)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 — TRUE WHOLE-MD (solid) + EXACT FORCE-ONLY (dashed)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.60, 6.2), 0.40, MUST - 6.2, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

# Exact force-only frontier (dashed) vs Whole-MD frontier (solid)
stairs(ax, front(STO_B200_FORCE_REF), color=GRAY, lw=1.5, ls="--", zorder=2)
stairs(ax, front([(w, vf) for _, vf, _, w, _ in STO_B200_MD]), color=INK, lw=2.5, zorder=4)

# Connect exact -> whole-MD with faint horizontal arrows/lines for key models
for nm, vf, f_ns, w_ns, kind in STO_B200_MD:
    ax.plot([f_ns, w_ns], [vf, vf], color=GRAY, lw=0.75, alpha=0.45, zorder=3)
    scatter_kind(ax, f_ns, vf, kind, hollow=True)
    scatter_kind(ax, w_ns, vf, kind, hollow=False)

ANN_B = [
    ("s14n13 (2L TL): 37.4\n0.91 force / 1.24 whole!", (1.237, 37.43), (1.75, 45.0), "left", RED,    True),
    ("s19n05 (1L SB L=1):\n29.4 @ 1.76 / 2.29 whole",  (2.289, 29.39), (3.10, 31.5), "left", BLUE,   True),
    ("s18n21 (1L SB): 24.4 @ 2.90",                     (2.903, 24.41), (3.75, 25.0), "left", BLUE,   False),
    ("s17n04 (1L lin): 20.0 @ 2.93",                    (2.928, 20.01), (4.10, 21.5), "left", TEAL,   False),
    ("s17n05 (1L lin): 17.6 @ 3.11",                    (3.107, 17.64), (4.20, 17.4), "left", TEAL,   True),
    ("s15n21 (B2-R): 18.0 @ 3.14",                      (3.137, 18.03), (4.55, 19.3), "left", ORANGE, False),
    ("s19n01 (1L SB L=1): 19.8 @ 3.54",                 (3.536, 19.75), (5.55, 22.8), "left", BLUE,   False),
    ("s17n15 (B2-R): 13.5 @ 3.50",                      (3.495, 13.49), (4.55, 15.2), "left", ORANGE, True),
    ("s19n04 (1L SB): 14.1 @ 4.50",                     (4.497, 14.10), (5.75, 14.3), "left", BLUE,   False),
    ("s17n01 (1L lin): 11.9 @ 4.00",                    (3.999, 11.90), (5.40, 12.6), "left", TEAL,   False),
    ("s18n18 (1L SB): 11.0 @ 5.21",                     (5.211, 11.00), (6.45, 11.5), "left", BLUE,   False),
    ("s14n12 (2L TL CHAMP!):\n10.44 @ 2.39 / 2.81 whole!", (2.807, 10.44), (0.60, 11.5), "left", RED,  True),
    ("s16n07 (2L TL+v):\n9.90 @ 3.51 / 4.19",           (4.191,  9.90), (0.60,  9.35), "left", RED,   False),
    ("s19n03 (1L SB C16): 9.34 @ 5.45",                 (5.448,  9.34), (6.50,  9.95), "left", BLUE,  True),
    ("s19n11 (1L SB2 DIET):\n8.50 @ 6.41 / 7.49",       (7.492,  8.50), (3.40,  8.45), "left", PURPLE,True),
    ("s19n12 (1L SB2 C16):\n7.07 @ 6.79 / 7.87",        (7.873,  7.07), (3.40,  6.78), "left", PURPLE,True),
    ("s18n07 (WORLD REC!):\n6.92 @ 7.21 / 8.75 whole",  (8.750,  6.92), (5.85,  6.38), "left", PURPLE,True),
    ("2L exact force front\n(s12b09: 7.44 @ 2.88)",     (2.878,  7.44), (0.60,  7.45), "left", INK2,  False),
]
for lab, xy, xyt, ha, col, bold in ANN_B:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.4, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.70, alpha=0.65))

ax.text(4.85, 53.0,
        "Key Finding (ws18 + ws19, B200):\n"
        "• Accuracy: Pure-1L Sweep B clears 6.92 meV/A\n"
        "  (s18n07) & 7.07 (s19n12) with ZERO Layer 2!\n"
        "• Whole-MD speed: 2L B2-V TL dominates by 1.8-2.4x!\n"
        "  s14n12 (10.44): 2.81 ns whole vs s19n03 (9.34): 5.45 ns.\n"
        "  Why: r0=5.5 Sweep A+B (1.61 ns) + L0vec CG bloat in L1.\n"
        "• Melt safety: train_melt.xyz 0/5 blown up to 3000K\n"
        "  (s18n13, s19n06, s18n14) vs 2-3/5 on train.xyz!",
        fontsize=6.35, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8f0", edgecolor=ORANGE, lw=0.9, alpha=0.95), zorder=9)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200\n(0.91 force,\n1.24 whole)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(4, -26), textcoords="offset points", fontsize=7.0, color=GREEN, fontweight="bold")

ax.set_xlim(0.45, 9.55)
ax.set_ylim(6.05, 56.0)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 50])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200: Whole-MD (solid) vs Exact Force (dashed)", loc="left", fontsize=10.8, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, 300-step 600K NVE, <= 0.27% drift)", fontsize=8.4, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100-SXM4-80GB — SAME-SKU WHOLE-MD vs EXACT FORCE
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.2, 6.15), 3.8, MUST - 6.15, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front([(f, vf) for _, vf, f, _, _ in STO_A80_MD]), color=GRAY, lw=1.5, ls="--", zorder=2)
stairs(ax, front([(w, vf) for _, vf, _, w, _ in STO_A80_MD]), color=INK, lw=2.5, zorder=4)

# V17 same-SKU A100-80GB reference markers
for w17, vf in STO_A80_V17_WHOLE:
    ax.scatter([w17], [vf], s=46, marker="x", color=GRAY, lw=1.2, zorder=3)

for nm, vf, f_ns, w_ns, kind in STO_A80_MD:
    ax.plot([f_ns, w_ns], [vf, vf], color=GRAY, lw=0.75, alpha=0.45, zorder=3)
    scatter_kind(ax, f_ns, vf, kind, hollow=True)
    scatter_kind(ax, w_ns, vf, kind, hollow=False)

ANN_A = [
    ("s14n13 (2L TL): 37.4\n2.03 force / 2.65 whole!\n(-0.53 ns vs V17 A80!)", (2.653, 37.43), (5.5, 43.0), "left", RED, True),
    ("s19n05 (1L SB L=1):\n29.4 @ 3.87 / 4.92 whole!",  (4.923, 29.39), (8.2, 30.0), "left", BLUE,   True),
    ("s18n21 (1L SB): 24.4 @ 6.22",                     (6.215, 24.41), (9.5, 24.5), "left", BLUE,   False),
    ("s19n01 (1L SB): 19.8 @ 7.52",                     (7.519, 19.75), (11.2, 21.0),"left", BLUE,   False),
    ("s15n21 (B2-R): 18.0 @ 7.35 (V17)",                (7.347, 18.03), (11.2, 17.8),"left", ORANGE, False),
    ("s17n15 (B2-R): 13.5 @ 8.15 (V17)",                (8.151, 13.49), (12.0, 14.5),"left", ORANGE, True),
    ("s14n12 (2L TL CHAMP!):\n10.44 @ 5.34 / 6.25 whole!\n(-0.58 ns vs V17 A80!)", (6.245, 10.44), (1.15, 12.2), "left", RED, True),
    ("s16n07 (2L TL+v):\n9.90 @ 7.91 / 9.33 whole",     (9.331,  9.90), (1.15,  9.2), "left", RED,   False),
    ("s18n18 (1L SB): 11.0 @ 11.44",                    (11.441, 11.00),(14.2, 11.6), "left", BLUE,  False),
    ("s19n03 (1L SB): 9.34 @ 11.96",                    (11.957,  9.34),(14.5,  9.7), "left", BLUE,  True),
    ("s19n11 (1L SB2):\n8.50 @ 14.36 / 16.49",          (16.490,  8.50),(7.6,   8.35),"left", PURPLE,True),
    ("s19n12 (1L SB2):\n7.07 @ 15.52 / 17.66",          (17.661,  7.07),(7.6,   7.18),"left", PURPLE,True),
    ("s18n07 (6.92): 16.88 / 20.18 whole",              (20.184,  6.92),(11.2,  6.38),"left", PURPLE,True),
]
for lab, xy, xyt, ha, col, bold in ANN_A:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.4, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.70, alpha=0.65))

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s14n13: 2.65 whole,\ns19n05: 4.92 whole)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(5, -32), textcoords="offset points",
            fontsize=6.8, color=GREEN, fontweight="bold")

ax.set_xlim(0.85, 21.6)
ax.set_ylim(6.05, 56.0)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 50])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100-SXM4-80GB (explicit same-SKU, ws19)", loc="left", fontsize=10.6, color=INK, fontweight="bold")
ax.set_xlabel("A100-SXM4-80GB ns / atom-step (320K atoms, <= 0.12% drift)", fontsize=8.4, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water (< 34 meV/A bar) on B200 — Whole-MD vs Exact Force
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.02, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(2, 4), textcoords="offset points", fontsize=7.3, color=RED, ha="left", fontweight="bold")

stairs(ax, front([(f, vf) for _, vf, f, _, _, _ in WAT_B200_MD]), color=GRAY, lw=1.5, ls="--", zorder=2)
stairs(ax, front([(w, vf) for _, vf, _, w, _, _ in WAT_B200_MD]), color=INK, lw=2.4, zorder=4)

for nm, vf, f_ns, w_ns, a80, kind in WAT_B200_MD:
    ax.plot([f_ns, w_ns], [vf, vf], color=GRAY, lw=0.75, alpha=0.45, zorder=3)
    scatter_kind(ax, f_ns, vf, kind, hollow=True)
    scatter_kind(ax, w_ns, vf, kind, hollow=False)

ANN_W = [
    ("s12b06w (1L B2-P):\n33.26 @ 2.13 / 3.62 whole\n(A80: 7.52 whole)", (3.621, 33.26), (4.45, 35.6), "left", GREEN,  True),
    ("s16n18w (2L B2-R DIET):\n31.90 @ 2.83 / 4.58 whole",                (4.577, 31.90), (5.55, 32.35),"left", ORANGE, True),
    ("s16n16w (H2=0):\n31.27 @ 4.59",                                     (4.585, 31.27), (5.55, 30.35),"left", ORANGE, False),
    ("s15n08w (2L B2-R C16 CHAMP!):\n27.36 @ 3.52 / 5.36 whole (A80: 11.29)", (5.364, 27.36), (1.35, 28.05), "left", ORANGE, True),
    ("s19n09w (1L SB2): 33.39 @ 9.83",                                    (9.829, 33.39), (7.65, 35.55),"left", PURPLE, False),
    ("s19n13w (1L SB2): 32.76 @ 11.24",                                   (11.236, 32.76),(8.25, 34.45),"left", PURPLE, False),
    ("s19n14w (1L SB2, NO L2!):\n30.71 @ 8.32 / 11.07 whole",             (11.069, 30.71),(7.25, 28.85),"left", PURPLE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.15, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.68))

ax.set_xlim(1.20, 12.2)
ax.set_ylim(26.5, 36.8)
ax.set_title("Water — B200: Whole-MD (solid) vs Exact Force (dashed)", loc="left", fontsize=9.6, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (331,776 atoms, 300-step 300K NVE)", fontsize=8.2, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: True Whole-MD B200 Component Anatomy (round ws19)
# =========================================================================
ax = ax_k
style(ax)
# (label, exact_force, skin_tax, integ, reb_amort, sync, total_whole)
BARS = [
    ("STO s14n13 2L TL (37.4)",    0.926, 0.044, 0.041, 0.157, 0.075, 1.243),
    ("STO s19n05 1L SB L1 (29.4)", 1.763, 0.226, 0.046, 0.206, 0.049, 2.289),
    ("STO s14n12 2L TL (10.4!)",   2.460, 0.125, 0.043, 0.209, 0.041, 2.879),
    ("STO s19n01 1L SB L1 (19.8)", 2.635, 0.480, 0.042, 0.321, 0.059, 3.536),
    ("STO s19n03 1L SB C16 (9.3)", 4.466, 0.517, 0.044, 0.324, 0.097, 5.448),
    ("STO s19n12 1L SB2 (7.07!)",  6.793, 0.581, 0.046, 0.320, 0.133, 7.873),
    ("WAT s12b06w B2-P (33.3)",    2.126, 0.431, 0.043, 0.995, 0.026, 3.621),
    ("WAT s16n18w B2-R (31.9)",    2.831, 0.683, 0.044, 0.991, 0.028, 4.577),
    ("WAT s15n08w B2-R (27.4!)",   3.520, 0.829, 0.044, 0.933, 0.038, 5.364),
    ("WAT s19n14w 1L SB2 (30.7)",  8.315, 1.712, 0.044, 0.922, 0.076, 11.069),
]
SEG_COLS = [BLUE, ORANGE, GREEN, RED, GRAY]
SEG_LABS = ["Exact force", "Skin edge tax", "Integ (0.04)", "Amort rebuilds", "Graph/sync"]
ys = list(range(len(BARS)))
for yi, (name, f0, sk, itg, reb, syn, tot) in enumerate(BARS):
    left = 0.0
    for val, col in zip([f0, sk, itg, reb, syn], SEG_COLS):
        ax.barh(yi, val, left=left, height=0.64, color=col, edgecolor=SURF, lw=0.5)
        left += val
    ax.text(left + 0.14, yi, f"{tot:.2f} ns", va="center", ha="left", fontsize=6.8, color=INK, fontweight="bold")
ax.set_yticks(ys)
ax.set_yticklabels([b[0] for b in BARS], fontsize=6.8, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 12.6)
ax.set_xlabel("B200 ns / atom-step (300-step whole-MD, round ws19)", fontsize=8.2, color=INK2)
ax.set_title("True Whole-MD B200 Anatomy (note Water rebuilds ~0.95 ns & skin tax!)", loc="left", fontsize=9.1, color=INK, fontweight="bold")
ax.legend([Rectangle((0, 0), 1, 1, facecolor=c) for c in SEG_COLS], SEG_LABS,
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=6.6, ncol=2, handlelength=1.1)

handles = [
    Line2D([0], [0], marker="*", color="w", markerfacecolor=RED, markersize=12, label="2L B2-V TL (s14n13 / s14n12 / s16n07)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markersize=7.5, label="2L NO-L0 B2-R (STO & Water)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL, markersize=7.5, label="1L linear L0 (spn1+vec1+quad)"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=BLUE, markersize=8, label="NEW 1L Sweep B c1_v1 (V19-A)"),
    Line2D([0], [0], marker="P", color="w", markerfacecolor=PURPLE, markersize=8.5, label="NEW 1L Sweep B c2_v2 (V19-B: 6.92 STO, 30.7 Wat)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=GREEN, markersize=8, label="1L B2-P Water (s12b06w)"),
    Line2D([0], [0], color=INK, lw=2.4, label="Whole-MD Pareto front (filled)"),
    Line2D([0], [0], color=GRAY, lw=1.5, ls="--", label="Exact force-only front (hollow)"),
]
fig.suptitle("Loup-T Verified Whole-MD & Force-Only Pareto Frontiers — LOUPT_WS V18/V19 (4 Dec 2026, B200 & A100-SXM4-80GB)",
             y=0.985, fontsize=12.0, fontweight="bold", color=INK)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4,
           frameon=False, fontsize=7.6, columnspacing=1.1, handletextpad=0.45)

out = os.path.join(HERE, "pareto_3dec_n.png")
fig.subplots_adjust(top=0.845, bottom=0.075, left=0.045, right=0.985)
fig.savefig(out, dpi=180, facecolor=SURF)
print("wrote", out)
