"""Loup-T Verified Pareto Frontier, 4 Dec 2026 (post Modal round ws9 — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, <= 0.15% drift, LOUPT_WS V9b vs previous V8 & ws5b fronts).
- Panel 2: SrTiO3 on A100 (320K atoms, 2 opposite-order passes, <= 0.32% drift, LOUPT_WS V9b — breaking 13.65 meV/A under 5 ns!).
- Panel 3 (Top): Water Verified B200 & A100 Pareto (< 34 meV/A bar; 331,776 atoms, 2 passes, <= 0.11% drift — 32.58 @ 3.47 ns, 31.18 @ 3.71 ns, 30.73 @ 3.97 ns!).
- Panel 3 (Bottom): LOUPT_WS V8 -> V9b per-kernel speedup breakdown on B200 & A100.

Run: uv run --with matplotlib python pareto_3dec_g.py (writes pareto_3dec_g.png beside this file).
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
BLUE, ORANGE, GREEN, GRAY, RED, PURPLE, TEAL = (
    "#1d6fd0", "#ea6526", "#16967f", "#9b9a94", "#c23b22", "#7c3aed", "#0e7490"
)
INK, INK2, GRID, SURF = "#0b0b0b", "#4c4b47", "#e6e5e1", "#fcfcfb"
IDEAL, MUST, WATER_BAR = 20.0, 40.0, 34.0

# Previous afternoon measured B200 baseline (pareto_3dec_b)
PREV_B200 = [
    ("lmax1 nol0 3.3", 132.0, 0.75),
    ("kx0", 51.96, 1.09),
    ("lmax2 K3 3.3", 34.9, 1.50),
    ("L2_47 (km0)", 14.23, 2.41),
    ("L3_46", 13.48, 2.69),
    ("lmax2 5.0", 12.0, 2.98),
    ("2L36 (kob)", 9.07, 3.45),
    ("kt6 (2L36+t)", 8.23, 3.71),
    ("2L40 (koa)", 7.53, 4.15),
]

# Previous V8 measured frontier (round ws8)
PREV_WS8_B200 = [
    (0.905, 35.71), (1.155, 34.13), (1.418, 20.80), (1.631, 19.08),
    (1.788, 18.17), (1.913, 16.81), (1.956, 15.46), (2.199, 14.54),
    (2.423, 13.65), (2.641, 11.89), (2.833, 11.19), (2.875, 10.29),
    (3.213, 9.79),  (3.450, 9.07),  (3.710, 8.23),  (4.150, 7.53),
]
PREV_WS8_A100 = [
    (1.997, 35.71), (2.557, 34.13), (3.466, 20.80), (4.136, 19.08),
    (4.416, 18.17), (4.813, 15.46), (5.072, 13.65), (5.588, 11.89),
    (6.211, 11.19), (6.595, 10.29), (7.200, 9.07),  (7.750, 8.23),
    (8.650, 7.53),
]

# 100% ACTUAL MEASURED SrTiO3 B200 & A100 timings from Modal round ws9 (LOUPT_WS V9b, 320K atoms, 2 passes, <= 0.32% drift)
# plus verified ws8/V16/anchor baselines:
# (label, valid_F, b200_ns, a100_ns, kind)
STO_MEAS = [
    # LOUPT_WS V9b 2L B2-V (SIMT)
    ("s8n01_r2 (2L l1 nol0, ws8)",       35.71, 0.905,  1.997, "ws9_2L"),
    ("s8n12_r2 (2L l1 nol0+t45, ws8)",   34.13, 1.155,  2.557, "ws9_2L"),
    ("s8n02_r2 (2L l1 r0=4.5)",          20.80, 1.428,  3.195, "ws9_2L"),
    ("s8n19_r2 (2L l1 C0=1+dir)",        18.17, 1.805,  4.054, "ws9_2L"),
    ("s8n04_r2 (2L l1 C=16)",            16.81, 1.918,  4.374, "ws9_2L"),
    ("s8n13_r2 (2L l2 diet r0=4.5)",     13.65, 2.202,  4.787, "ws9_2L"),
    ("s9n18_r2 (2L l2 diet+dir r0=4.5)", 13.05, 2.357,  5.059, "ws9_2L"),
    # LOUPT_WS V9b 2L L=2 C=16 (TC)
    ("s9n02_r2 (2L l2 C=16 r0=4.5)",     11.89, 2.409,  5.288, "ws9_2L_tc"),
    ("s9n19_r2 (2L l2 C=16+dir r0=4.5)", 10.97, 2.545,  5.525, "ws9_2L_tc"),
    ("s9n12_r2 (2L l2 C=16+dir 3.3/3.2)",10.29, 2.783,  6.088, "ws9_2L_tc"),
    ("s9n23_r2 (2L l2 3.6/3.4 r0=4.5)",   8.99, 2.741,  5.946, "ws9_2L_tc"),
    ("s9n21_r2 (2L l2 3.6/3.4 r0=5.5)",   8.57, 2.981,  6.504, "ws9_2L_tc"),
    ("s9n22_r2 (2L l2 3.8/3.6 r0=5.5)",   8.17, 3.099,  6.746, "ws9_2L_tc"),
    # LOUPT_WS V9b 1L + B2-P (Sp=3 C0=1 & Sp=0 C0=4)
    ("s9n15_r2 (1L l2+dir q1)",          10.95, 2.611,  5.973, "ws9_1L_c1"),
    ("s9n17_r2 (1L l2+dir r0=4.5 q2d1)", 10.48, 2.719,  5.990, "ws9_1L_c1"),
    ("s9n11_r2 (1L l2+dir rc3.6 q2d1)",   9.79, 2.962,  6.552, "ws9_1L_c1"),
    ("s9n16_r2 (1L l2+dir rc3.8 q2d1)",   9.35, 3.052,  6.757, "ws9_1L_c1"),
    ("s8n08_r2 (1L C0=4+dir q1)",         8.70, 4.480, 11.784, "ws9_1L_c4"),
    ("s8n24_r2 (1L C0=4+dir q2d1)",       8.44, 4.845, 12.307, "ws9_1L_c4"),
    # Older anchors & V16 (for reference)
    ("s3n01 (1L l2 r0=5.5, V16)",        15.46, 1.956,  4.813, "v16_1L"),
    ("2L36 (kob)",                        9.07, 3.450,  7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                      8.23, 3.710,  7.750, "anchor_2L"),
    ("2L40 (koa)",                        7.53, 4.150,  8.650, "anchor_2L"),
]

# 100% ACTUAL MEASURED Water B200 & A100 timings (round ws9 V9b, 331,776 atoms, 2 passes, <= 0.11% drift)
WATER_MEAS = [
    # (label, valid_F, b200_ns, a100_ns, kind, color)
    ("s7n16w (2L l2 diet 3.6/3.4)",      36.79, 3.180,  6.827, "2L",    TEAL),
    ("s9n08w (2L l2 C=16 3.6/3.4)",      34.26, 3.665,  7.721, "2L_tc", PURPLE),
    ("s9n10w (1L Sp2 C0=1 rc3.6)",       32.58, 3.469,  7.718, "1L_c1", BLUE),
    ("s9n25w (1L Sp2 C0=1+dir rc3.6)",   31.18, 3.709,  8.177, "1L_c1", BLUE),
    ("s8n26w (1L Sp2 C0=1 rc3.8)",       31.80, 3.720,  8.276, "1L_c1", TEAL),
    ("s9n13w (1L Sp2 C0=1+dir rc3.8)",   30.73, 3.970,  8.738, "1L_c1", BLUE),
    ("s9n07w (2L l2 C=16 3.8/3.6)",      32.48, 4.038,  8.486, "2L_tc", PURPLE),
    ("s9n14w (2L l2 C=16+dir 3.8/3.6)",  31.70, 4.309,  8.952, "2L_tc", PURPLE),
    ("s9n09w (2L l2 C=16 4.0/3.8)",      31.10, 4.393,  9.204, "2L_tc", PURPLE),
    ("s9n24w (2L l2 C=16+dir 4.0/3.8)",  30.37, 4.678,  9.662, "2L_tc", PURPLE),
    ("s6n15w (1L C0=4+dir, ws8)",        29.17, 6.759, 15.651, "1L_c4", ORANGE),
    ("s6n16w (prev ws5b C0=4+dir)",      33.97, 5.550, 14.225, "old",   GRAY),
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
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig = plt.figure(figsize=(22.5, 9.2), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.30, 1.18, 1.04], height_ratios=[1.05, 1.05], hspace=0.38, wspace=0.22)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 (100% ACTUAL MEASURED, ROUND ws9 V9b)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.45, 6.4), 0.55, MUST - 6.4, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

stairs(ax, front([(c, e) for _, e, c in PREV_B200]), color=GRAY, lw=1.2, ls=":", zorder=1)
stairs(ax, front(PREV_WS8_B200), color=GRAY, lw=1.5, ls="--", zorder=2)
ax.annotate("prev V8 front\n(round ws8)", (2.875, 10.29), xytext=(3.68, 22.0), textcoords="data",
            fontsize=7.2, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=-0.15"))

meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws9_2L":
        ax.scatter([b2], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws9_2L_tc":
        ax.scatter([b2], [vf], s=118, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws9_1L_c1":
        ax.scatter([b2], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws9_1L_c4":
        ax.scatter([b2], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([b2], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ax.text(2.62, 85.0,
        "LOUPT_WS V9b breakthroughs (measured!):\n"
        "• s8n01_r2: 35.7 @ 0.905 ns (<1 ns record!)\n"
        "• s8n13_r2: 13.7 @ 2.202 ns (-0.22 ns vs V8!)\n"
        "• s9n23_r2 (2L 3.6/3.4 r0=4.5): 8.99 @ 2.74 ns!\n"
        "• s9n21_r2 (2L 3.6/3.4 r0=5.5): 8.57 @ 2.98 ns!\n"
        "• s9n22_r2 (2L 3.8/3.6 r0=5.5): 8.17 @ 3.10 ns!\n"
        "  (beats s8n24 8.44 @ 4.85 & 2L36 9.07 @ 3.45!)",
        fontsize=6.85, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f3ff", edgecolor=PURPLE, lw=0.9, alpha=0.95), zorder=8)

ANN_B200 = [
    ("s8n01: 35.7 @ 0.905 ns!", (0.905, 35.71), (1.18, 62.0),  "left",  BLUE,   True,  True),
    ("s8n12 (34.1 @ 1.16)",     (1.155, 34.13), (1.42, 44.0),  "left",  BLUE,   False, True),
    ("s8n02: 20.8 @ 1.43 ns",   (1.428, 20.80), (0.48, 23.0),  "left",  BLUE,   True,  True),
    ("s8n19 (18.2 @ 1.81)",     (1.805, 18.17), (0.48, 17.6),  "left",  BLUE,   False, True),
    ("s8n04: 16.8 @ 1.92 ns",   (1.918, 16.81), (0.48, 14.3),  "left",  BLUE,   True,  True),
    ("s3n01 (15.5 @ 1.96,V16)", (1.956, 15.46), (2.40, 18.0),  "left",  GREEN,  False, True),
    ("s8n13: 13.7 @ 2.20 ns!",  (2.202, 13.65), (2.52, 14.7),  "left",  BLUE,   True,  True),
    ("s9n02: 11.9 @ 2.41 ns",   (2.409, 11.89), (2.92, 12.6),  "left",  PURPLE, True,  True),
    ("s9n19: 11.0 @ 2.55 ns",   (2.545, 10.97), (2.15, 11.35), "right", PURPLE, True,  True),
    ("s9n23: 8.99 @ 2.74 ns!",  (2.741,  8.99), (2.20,  9.30), "right", PURPLE, True,  True),
    ("s9n21: 8.57 @ 2.98 ns!",  (2.981,  8.57), (2.20,  8.10), "right", PURPLE, True,  True),
    ("s9n22: 8.17 @ 3.10 ns!",  (3.099,  8.17), (2.20,  7.05), "right", PURPLE, True,  True),
    ("s9n11 (9.79 @ 2.96)",     (2.962,  9.79), (3.55, 10.95), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 3.45)",      (3.450,  9.07), (3.65,  9.70), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 3.71)",       (3.710,  8.23), (3.55,  7.55), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 4.15)",      (4.150,  7.53), (4.05,  6.80), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 4.48)",     (4.480,  8.70), (5.28, 10.45), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 4.85)",     (4.845,  8.44), (5.28,  7.50), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.0, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.905 ns measured!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.6, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 5.32)
ax.set_ylim(6.4, 90)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60, 80])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (LOUPT_WS V9b, 100% measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, <= 0.15% p1/p2 drift)", fontsize=9, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (100% ACTUAL MEASURED, ROUND ws9 V9b)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.4), 4.0, MUST - 6.4, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front(PREV_WS8_A100), color=GRAY, lw=1.5, ls="--", zorder=2)
meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.5, zorder=3)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws9_2L":
        ax.scatter([a1], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws9_2L_tc":
        ax.scatter([a1], [vf], s=118, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws9_1L_c1":
        ax.scatter([a1], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws9_1L_c4":
        ax.scatter([a1], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([a1], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ANN_A100 = [
    ("s8n01: 35.7 @ 2.00 ns!",  (1.997, 35.71), (2.40, 48.0),  "left",  BLUE,   True,  True),
    ("s8n12 (34.1 @ 2.56)",     (2.557, 34.13), (3.15, 36.5),  "left",  BLUE,   False, True),
    ("s8n02: 20.8 @ 3.20 ns!",  (3.195, 20.80), (1.28, 24.0),  "left",  BLUE,   True,  True),
    ("s8n19: 18.2 @ 4.05 ns!",  (4.054, 18.17), (1.28, 17.5),  "left",  BLUE,   True,  True),
    ("s8n04: 16.8 @ 4.37 ns!",  (4.374, 16.81), (1.28, 14.5),  "left",  BLUE,   True,  True),
    ("s8n13: 13.7 @ 4.79 ns!!", (4.787, 13.65), (1.28, 11.9),  "left",  BLUE,   True,  True),
    ("s9n18 (13.1 @ 5.06)",     (5.059, 13.05), (6.30, 16.2),  "left",  BLUE,   False, True),
    ("s9n02: 11.9 @ 5.29 ns",   (5.288, 11.89), (6.65, 13.5),  "left",  PURPLE, True,  True),
    ("s9n19: 11.0 @ 5.53 ns",   (5.525, 10.97), (7.10, 11.6),  "left",  PURPLE, True,  True),
    ("s9n23: 8.99 @ 5.95 ns!!", (5.946,  8.99), (4.65,  9.20), "right", PURPLE, True,  True),
    ("s9n21: 8.57 @ 6.50 ns!",  (6.504,  8.57), (4.65,  8.00), "right", PURPLE, True,  True),
    ("s9n22: 8.17 @ 6.75 ns!",  (6.746,  8.17), (4.65,  7.05), "right", PURPLE, True,  True),
    ("s9n11 (9.79 @ 6.55)",     (6.552,  9.79), (8.25, 10.35), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 7.20)",      (7.200,  9.07), (8.60,  9.15), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 7.75)",       (7.750,  8.23), (9.10,  8.15), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 8.65)",      (8.650,  7.53), (9.45,  6.90), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 11.78)",    (11.784, 8.70), (13.15, 9.85), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 12.31)",    (12.307, 8.44), (13.15, 7.35), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.0, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s8n01: 2.00 ns!\ns8n02: 3.20 ns!\ns8n19: 4.05 ns!\ns8n04: 4.37 ns!\ns8n13: 4.79 ns!!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -64), textcoords="offset points",
            fontsize=7.1, color=GREEN, fontweight="bold")

ax.set_xlim(1.20, 13.3)
ax.set_ylim(6.4, 60)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (LOUPT_WS V9b, 100% measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("A100 ns / atom-step (320K atoms, <= 0.32% p1/p2 drift)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Verified B200 & A100 Pareto (331,776 atoms, < 34 bar!)
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(-2, 4), textcoords="offset points", fontsize=7.4, color=RED, ha="right", fontweight="bold")

# Previous V8 front vs new V9b front
old_w = [(3.520, 36.79), (4.244, 34.29), (4.254, 31.80), (6.123, 31.34), (6.759, 29.17)]
stairs(ax, front(old_w), color=GRAY, lw=1.4, ls="--", zorder=2)
new_w = [(b2, vf) for _, vf, b2, _, kind, _ in WATER_MEAS if kind != "old"]
stairs(ax, front(new_w), color=BLUE, lw=2.3, zorder=3)

for lab, vf, b2, a1, kind, col in WATER_MEAS:
    mk = "*" if kind == "2L_tc" else ("o" if kind == "2L" else ("D" if kind.startswith("1L") else "s"))
    sz = 110 if kind == "2L_tc" else (78 if kind != "old" else 44)
    ax.scatter([b2], [vf], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.1, zorder=6)

ANN_W = [
    ("s7n16w: 36.8 @ 3.18\n(A100: 6.83)",         (3.180, 36.79), (3.92, 37.35), "left",  TEAL,   False),
    ("s9n10w: 32.6 @ 3.47 ns!\n(A100: 7.72!)",    (3.469, 32.58), (2.28, 33.10), "left",  BLUE,   True),
    ("s9n25w: 31.2 @ 3.71 ns!\n(A100: 8.18!)",    (3.709, 31.18), (2.28, 30.80), "left",  BLUE,   True),
    ("s9n13w: 30.7 @ 3.97 ns!\n(A100: 8.74!)",    (3.970, 30.73), (3.00, 28.85), "left",  BLUE,   True),
    ("s9n24w: 30.4 @ 4.68\n(A100: 9.66)",         (4.678, 30.37), (4.95, 32.20), "left",  PURPLE, True),
    ("prev V8 front (s8n26w 4.25)",               (4.254, 31.80), (4.72, 35.30), "left",  GRAY,   False),
    ("s6n15w: 29.2 @ 6.76\n(A100: 15.65)",        (6.759, 29.17), (5.05, 28.05), "left",  ORANGE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.6, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.65))

ax.set_xlim(2.20, 7.15)
ax.set_ylim(27.2, 38.4)
ax.set_title("Water — B200 & A100 (331K atoms, V9b!)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (A100 in labels)", fontsize=8.5, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: LOUPT_WS V9b B200 Kernel Anatomy (new <9 & Water kings!)
# =========================================================================
ax = ax_k
style(ax)
BARS = [
    ("s8n13 (13.7, B200)",   [0.135, 0.672, 0.461, 0.301, 0.445, 0.262], 2.202),
    ("s9n23 (8.99, B200)",   [0.158, 0.864, 0.557, 0.380, 0.525, 0.339], 2.741),
    ("s9n21 (8.57, B200)",   [0.244, 0.865, 0.557, 0.384, 0.519, 0.493], 2.981),
    ("s9n22 (8.17, B200)",   [0.245, 0.921, 0.570, 0.384, 0.570, 0.493], 3.099),
    ("s9n25w (31.2, B200)",  [0.280, 1.012, 0.786, 0.341, 0.796, 0.562], 3.709),
    ("s9n13w (30.7, B200)",  [0.285, 1.149, 0.786, 0.341, 0.926, 0.562], 3.970),
]
SEG_COLS = [TEAL, BLUE, PURPLE, GREEN, ORANGE, RED]
SEG_LABS = ["k0", "l1f", "a3 / b2p", "dG", "l1b", "k0b"]
ys = list(range(len(BARS)))
for yi, (name, segs, tot_m) in enumerate(BARS):
    s_sum = sum(segs)
    scale = tot_m / s_sum if s_sum > 0 else 1.0
    left = 0.0
    for val, col in zip(segs, SEG_COLS):
        w = val * scale
        ax.barh(yi, w, left=left, height=0.62, color=col, edgecolor=SURF, lw=0.6)
        left += w
    ax.text(left + 0.07, yi, f"{tot_m:.2f} ns", va="center", ha="left", fontsize=7.5, color=INK, fontweight="bold")
ax.set_yticks(ys)
ax.set_yticklabels([b[0] for b in BARS], fontsize=7.5, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 5.20)
ax.set_xlabel("B200 ns / atom-step (measured total, round ws9 V9b)", fontsize=8.5, color=INK2)
ax.set_title("LOUPT_WS V9b B200 kernel anatomy (new champions)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
ax.legend([Rectangle((0, 0), 1, 1, facecolor=c) for c in SEG_COLS], SEG_LABS,
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=7.0, ncol=2, handlelength=1.1)

handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="LOUPT_WS V9b: 2L B2-V (SIMT)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=PURPLE, markersize=11, label="LOUPT_WS V9b: 2L L=2 C=16 (TC)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markersize=7.5, label="LOUPT_WS V9b: 1L Sp=S C0=1 (TC)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markersize=7.5, label="LOUPT_WS V9b: 1L C0=4+dir (TC)"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=GREEN, markersize=7.5, label="V16 1L (baseline)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=INK2, markersize=6.5, label="2L36/kt6/2L40 anchors"),
    Line2D([0], [0], color=GRAY, lw=1.5, ls="--", label="Previous V8 front (ws8)"),
]
fig.suptitle("Loup-T Verified Pareto Frontier — LOUPT_WS V9b (4 Dec 2026, 100% Actual Measured B200 & A100)",
             y=0.985, fontsize=12.5, fontweight="bold", color=INK)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4,
           frameon=False, fontsize=8.3, columnspacing=1.3, handletextpad=0.5)

out = os.path.join(HERE, "pareto_3dec_g.png")
fig.subplots_adjust(top=0.845, bottom=0.08, left=0.045, right=0.985)
fig.savefig(out, dpi=180, facecolor=SURF)
print("wrote", out)
