"""Loup-T Verified Pareto Frontier, 4 Dec 2026 (post Modal round ws10 — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, <= 0.11% drift, LOUPT_WS V10b vs V9b & afternoon baselines).
- Panel 2: SrTiO3 on A100 (320K atoms, A100-SXM4-80GB, 2 passes, <= 0.17% drift — 10.97 meV/A under 5 ns, 8.17 under 6 ns!).
- Panel 3 (Top): Water Verified B200 & A100 Pareto (< 34 meV/A bar; 331,776 atoms, <= 0.09% drift — 31.84 @ 3.02 ns, 29.62 @ 3.50 ns!).
- Panel 3 (Bottom): LOUPT_WS V10b B200 kernel anatomy across the new champions.

Run: python3 pareto_3dec_h.py (writes pareto_3dec_h.png beside this file).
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

# Previous V9b measured frontier (round ws9, B200 & A100-40GB)
PREV_WS9_B200 = [
    (0.905, 35.71), (1.155, 34.13), (1.428, 20.80), (1.805, 18.17),
    (1.918, 16.81), (1.956, 15.46), (2.202, 13.65), (2.357, 13.05),
    (2.409, 11.89), (2.545, 10.97), (2.741, 8.99),  (2.981, 8.57),
    (3.099, 8.17),  (4.150, 7.53),
]
PREV_WS9_A100 = [
    (1.997, 35.71), (2.557, 34.13), (3.195, 20.80), (4.054, 18.17),
    (4.374, 16.81), (4.787, 13.65), (5.059, 13.05), (5.288, 11.89),
    (5.525, 10.97), (5.946, 8.99),  (6.504, 8.57),  (6.746, 8.17),
    (8.650, 7.53),
]

# 100% ACTUAL MEASURED SrTiO3 B200 & A100 timings from Modal round ws10 (LOUPT_WS V10b, 320K atoms, 2 passes, <= 0.17% drift)
# plus verified ws9/V16/anchor baselines:
# (label, valid_F, b200_ns, a100_ns, kind)
STO_MEAS = [
    # LOUPT_WS V10b 2L B2-V (SIMT)
    ("s8n01_r2 (2L l1 nol0 H2=8)",        35.71, 0.906,  1.845, "ws10_2L"),
    ("s10n05_r2 (2L l1 nol0 H2=16)",      35.32, 0.983,  1.970, "ws10_2L"),
    ("s10n06_r2 (2L l1 nol0 3.6/3.4)",    32.10, 1.063,  2.154, "ws10_2L"),
    ("s8n02_r2 (2L l1 r0=4.5)",           20.80, 1.418,  3.030, "ws10_2L"),
    ("s10n07_r2 (2L l1+dir r0=4.0)",      20.74, 1.516,  3.168, "ws10_2L"),
    ("s10n08_r2 (2L l1+dir r0=4.5)",      18.86, 1.594,  3.360, "ws10_2L"),
    ("s8n19_r2 (2L l1+dir r0=5.5)",       18.17, 1.742,  3.766, "ws10_2L"),
    ("s10n09_r2 (2L l1 C=16 r0=4.5)",     17.55, 1.918,  4.120, "ws10_2L"),
    ("s8n04_r2 (2L l1 C=16 r0=5.5)",      16.81, 1.911,  4.218, "ws10_2L"),
    ("s8n13_r2 (2L l2 diet r0=4.5)",      13.65, 2.172,  4.477, "ws10_2L"),
    ("s9n18_r2 (2L l2 diet+dir r0=4.5)",  13.05, 2.293,  4.843, "ws10_2L"),
    # LOUPT_WS V10b 2L L=2 C=16 (TC)
    ("s9n02_r2 (2L l2 C=16 r0=4.5)",      11.89, 2.119,  4.534, "ws10_2L_tc"),
    ("s9n19_r2 (2L l2 C=16+dir r0=4.5)",  10.97, 2.230,  4.883, "ws10_2L_tc"),
    ("s10n03_r2 (2L l2 3.3/3.2 H2=16)",    9.80, 2.548,  5.563, "ws10_2L_tc"),
    ("s9n23_r2 (2L l2 3.6/3.4 r0=4.5)",    8.99, 2.391,  5.238, "ws10_2L_tc"),
    ("s9n21_r2 (2L l2 3.6/3.4 r0=5.5)",    8.57, 2.617,  5.674, "ws10_2L_tc"),
    ("s9n22_r2 (2L l2 3.8/3.6 r0=5.5)",    8.17, 2.707,  5.947, "ws10_2L_tc"),
    # LOUPT_WS V10b 1L + B2-P (Sp=3 C0=1 & Sp=0 C0=4)
    ("s10n01_r2 (1L l2+dir l0=6 nb2=8)",   9.50, 2.633,  6.046, "ws10_1L_c1"),
    ("s9n11_r2 (1L l2+dir rc3.6 q2d1)",    9.79, 2.633,  6.043, "ws10_1L_c1"),
    ("s8n08_r2 (1L C0=4+dir q1, ws9)",     8.70, 4.480, 11.784, "ws10_1L_c4"),
    ("s8n24_r2 (1L C0=4+dir q2d1, ws9)",   8.44, 4.845, 12.307, "ws10_1L_c4"),
    # Older anchors & V16 (for reference)
    ("s3n01 (1L l2 r0=5.5, V16)",         15.46, 1.956,  4.813, "v16_1L"),
    ("2L36 (kob)",                         9.07, 3.450,  7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                       8.23, 3.710,  7.750, "anchor_2L"),
    ("2L40 (koa)",                         7.53, 4.150,  8.650, "anchor_2L"),
]

# 100% ACTUAL MEASURED Water B200 & A100 timings (round ws10 V10b, 331,776 atoms, 2 passes, <= 0.09% drift)
WATER_MEAS = [
    # (label, valid_F, b200_ns, a100_ns, kind, color)
    ("s7n16w (2L l2 diet 3.6/3.4)",       36.79, 3.180,  6.628, "2L",    TEAL),
    ("s10n13w (1L rc3.3+dir l0=6 nb2=8)", 31.84, 3.018,  6.554, "1L_c1", BLUE),
    ("s9n10w (1L rc3.6)",                 32.58, 3.105,  6.803, "1L_c1", TEAL),
    ("s10n14w (1L rc3.4+dir l0=6 nb2=8)", 31.36, 3.122,  6.799, "1L_c1", BLUE),
    ("s9n25w (1L rc3.6+dir)",             31.18, 3.295,  7.170, "1L_c1", BLUE),
    ("s10n12w (2L 3.6/3.4+dir H2=16)",    31.51, 3.379,  7.182, "2L_tc", PURPLE),
    ("s9n13w (1L rc3.8+dir)",             30.73, 3.491,  7.622, "1L_c1", TEAL),
    ("s10n02w (1L rc3.8+dir l0=6 nb2=8)", 29.62, 3.495,  7.617, "1L_c1", BLUE),
    ("s10n04w (2L 3.8/3.6+dir H2=16)",    30.93, 3.683,  7.847, "2L_tc", PURPLE),
    ("s9n24w (2L 4.0/3.8+dir)",           30.37, 3.848,  8.216, "2L_tc", PURPLE),
    ("s6n15w (1L C0=4+dir, ws8)",         29.17, 6.759, 15.651, "1L_c4", ORANGE),
    ("s6n16w (prev ws5b C0=4+dir)",       33.97, 5.550, 14.225, "old",   GRAY),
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
# PANEL 1: SrTiO3 B200 (100% ACTUAL MEASURED, ROUND ws10 V10b)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.42, 6.4), 0.58, MUST - 6.4, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

stairs(ax, front([(c, e) for _, e, c in PREV_B200]), color=GRAY, lw=1.2, ls=":", zorder=1)
stairs(ax, front(PREV_WS9_B200), color=GRAY, lw=1.5, ls="--", zorder=2)
ax.annotate("prev V9b front\n(round ws9)", (2.981, 8.57), xytext=(3.68, 15.2), textcoords="data",
            fontsize=7.2, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=0.18"))

meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws10_2L":
        ax.scatter([b2], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws10_2L_tc":
        ax.scatter([b2], [vf], s=122, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws10_1L_c1":
        ax.scatter([b2], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws10_1L_c4":
        ax.scatter([b2], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([b2], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ax.text(2.58, 85.0,
        "LOUPT_WS V10b breakthroughs (measured!):\n"
        "• s8n01 / s10n05: 35.7 @ 0.906 / 35.3 @ 0.983 ns!\n"
        "• s10n06 (H2=16): 32.1 @ 1.063 ns (-2.0 meV/A!)\n"
        "• s10n08 (<20 record): 18.9 @ 1.594 ns!\n"
        "• s9n02 / s9n19: 11.9 @ 2.12 / 11.0 @ 2.23 ns!\n"
        "• s9n23 (2L 3.6/3.4): 8.99 @ 2.391 ns! (-0.35 ns)\n"
        "• s9n22 (2L 3.8/3.6): 8.17 @ 2.707 ns! (-0.39 ns)",
        fontsize=6.8, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f3ff", edgecolor=PURPLE, lw=0.9, alpha=0.95), zorder=8)

ANN_B200 = [
    ("s8n01: 35.7 @ 0.906 ns!", (0.906, 35.71), (1.14, 64.0),  "left",  BLUE,   True,  True),
    ("s10n05: 35.3 @ 0.983!",   (0.983, 35.32), (1.28, 49.0),  "left",  BLUE,   True,  True),
    ("s10n06: 32.1 @ 1.06 ns!", (1.063, 32.10), (1.35, 36.5),  "left",  BLUE,   True,  True),
    ("s8n02: 20.8 @ 1.42 ns",   (1.418, 20.80), (0.46, 23.8),  "left",  BLUE,   True,  True),
    ("s10n08: 18.9 @ 1.59 ns!", (1.594, 18.86), (0.46, 18.0),  "left",  BLUE,   True,  True),
    ("s8n04: 16.8 @ 1.91 ns",   (1.911, 16.81), (0.46, 14.3),  "left",  BLUE,   True,  True),
    ("s3n01 (15.5 @ 1.96,V16)", (1.956, 15.46), (2.42, 17.5),  "left",  GREEN,  False, True),
    ("s9n02: 11.9 @ 2.12 ns!",  (2.119, 11.89), (2.52, 13.7),  "left",  PURPLE, True,  True),
    ("s9n19: 11.0 @ 2.23 ns!",  (2.230, 10.97), (2.68, 11.7),  "left",  PURPLE, True,  True),
    ("s9n23: 8.99 @ 2.39 ns!",  (2.391,  8.99), (1.88,  9.30), "right", PURPLE, True,  True),
    ("s9n21: 8.57 @ 2.62 ns!",  (2.617,  8.57), (1.88,  8.10), "right", PURPLE, True,  True),
    ("s9n22: 8.17 @ 2.71 ns!!", (2.707,  8.17), (1.88,  7.05), "right", PURPLE, True,  True),
    ("s10n01 (9.50 @ 2.63)",    (2.633,  9.50), (3.18, 10.65), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 3.45)",      (3.450,  9.07), (3.62,  9.55), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 3.71)",       (3.710,  8.23), (3.55,  7.55), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 4.15)",      (4.150,  7.53), (4.05,  6.78), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 4.48)",     (4.480,  8.70), (5.28, 10.45), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 4.85)",     (4.845,  8.44), (5.28,  7.50), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.9, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.906 & 0.983 ns!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.5, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 5.32)
ax.set_ylim(6.4, 90)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60, 80])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (LOUPT_WS V10b, 100% measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, <= 0.11% p1/p2 drift)", fontsize=9, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (100% ACTUAL MEASURED, ROUND ws10 V10b, A100-SXM4-80GB)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.4), 4.0, MUST - 6.4, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front(PREV_WS9_A100), color=GRAY, lw=1.5, ls="--", zorder=2)
meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.5, zorder=3)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws10_2L":
        ax.scatter([a1], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws10_2L_tc":
        ax.scatter([a1], [vf], s=122, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws10_1L_c1":
        ax.scatter([a1], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws10_1L_c4":
        ax.scatter([a1], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([a1], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ANN_A100 = [
    ("s8n01: 35.7 @ 1.85 ns!",  (1.845, 35.71), (2.20, 49.0),  "left",  BLUE,   True,  True),
    ("s10n06: 32.1 @ 2.15 ns!", (2.154, 32.10), (2.75, 35.5),  "left",  BLUE,   True,  True),
    ("s8n02: 20.8 @ 3.03 ns",   (3.030, 20.80), (1.28, 26.8),  "left",  BLUE,   True,  True),
    ("s10n08: 18.9 @ 3.36 ns!", (3.360, 18.86), (1.28, 18.0),  "left",  BLUE,   True,  True),
    ("s8n04: 16.8 @ 4.22 ns",   (4.218, 16.81), (1.28, 14.8),  "left",  BLUE,   True,  True),
    ("s8n13: 13.7 @ 4.48 ns!",  (4.477, 13.65), (1.28, 12.6),  "left",  BLUE,   True,  True),
    ("s9n02: 11.9 @ 4.53 ns!!", (4.534, 11.89), (6.05, 15.2),  "left",  PURPLE, True,  True),
    ("s9n19: 11.0 @ 4.88 ns!!", (4.883, 10.97), (6.40, 12.6),  "left",  PURPLE, True,  True),
    ("s9n23: 8.99 @ 5.24 ns!!", (5.238,  8.99), (4.45,  9.20), "right", PURPLE, True,  True),
    ("s9n21: 8.57 @ 5.67 ns!",  (5.674,  8.57), (4.45,  8.00), "right", PURPLE, True,  True),
    ("s9n22: 8.17 @ 5.95 ns!!", (5.947,  8.17), (4.45,  7.05), "right", PURPLE, True,  True),
    ("s10n01 (9.50 @ 6.05)",    (6.046,  9.50), (7.60, 10.55), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 7.20)",      (7.200,  9.07), (8.45,  9.25), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 7.75)",       (7.750,  8.23), (8.95,  8.20), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 8.65)",      (8.650,  7.53), (9.35,  6.90), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 11.78)",    (11.784, 8.70), (13.15, 9.85), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 12.31)",    (12.307, 8.44), (13.15, 7.35), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.9, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s8n01: 1.85 ns!\ns10n08: 3.36 ns!\ns8n13: 4.48 ns!\ns9n02: 4.53 ns!\ns9n19: 4.88 ns!!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -66), textcoords="offset points",
            fontsize=7.0, color=GREEN, fontweight="bold")

ax.set_xlim(1.20, 13.3)
ax.set_ylim(6.4, 60)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (LOUPT_WS V10b, 100% measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("A100-SXM4-80GB ns / atom-step (320K atoms, <= 0.17% drift)", fontsize=8.8, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Verified B200 & A100 Pareto (331,776 atoms, < 34 bar!)
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(-2, 4), textcoords="offset points", fontsize=7.4, color=RED, ha="right", fontweight="bold")

# Previous V9b front vs new V10b front
old_w = [(3.180, 36.79), (3.469, 32.58), (3.709, 31.18), (3.970, 30.73), (4.678, 30.37), (6.759, 29.17)]
stairs(ax, front(old_w), color=GRAY, lw=1.4, ls="--", zorder=2)
new_w = [(b2, vf) for _, vf, b2, _, kind, _ in WATER_MEAS if kind != "old"]
stairs(ax, front(new_w), color=BLUE, lw=2.4, zorder=3)

for lab, vf, b2, a1, kind, col in WATER_MEAS:
    mk = "*" if kind == "2L_tc" else ("o" if kind == "2L" else ("D" if kind.startswith("1L") else "s"))
    sz = 110 if kind == "2L_tc" else (80 if kind != "old" else 44)
    ax.scatter([b2], [vf], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.1, zorder=6)

ANN_W = [
    ("s7n16w: 36.8 @ 3.18",                       (3.180, 36.79), (3.85, 37.30), "left",  TEAL,   False),
    ("s10n13w: 31.8 @ 3.02 ns!!\n(A100: 6.55!!)", (3.018, 31.84), (1.92, 32.85), "left",  BLUE,   True),
    ("s10n14w: 31.4 @ 3.12 ns!\n(A100: 6.80!)",   (3.122, 31.36), (1.92, 30.65), "left",  BLUE,   True),
    ("s9n25w: 31.2 @ 3.30",                       (3.295, 31.18), (3.95, 32.40), "left",  BLUE,   False),
    ("s10n02w: 29.6 @ 3.50 ns!!\n(A100: 7.62!!)", (3.495, 29.62), (2.05, 28.45), "left",  BLUE,   True),
    ("s9n24w: 30.4 @ 3.85\n(A100: 8.22)",         (3.848, 30.37), (4.55, 31.05), "left",  PURPLE, True),
    ("prev V9b front (s9n10w 3.47)",              (3.469, 32.58), (4.45, 35.40), "left",  GRAY,   False),
    ("s6n15w: 29.2 @ 6.76\n(A100: 15.65)",        (6.759, 29.17), (5.05, 28.20), "left",  ORANGE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.55, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.65))

ax.set_xlim(1.85, 7.15)
ax.set_ylim(27.3, 38.4)
ax.set_title("Water — B200 & A100 (331K atoms, V10b!)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (A100 in labels)", fontsize=8.5, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: LOUPT_WS V10b B200 Kernel Anatomy (new champions!)
# =========================================================================
ax = ax_k
style(ax)
BARS = [
    ("s10n08 (18.9, B200)",  [0.158, 0.304, 0.525, 0.112, 0.272, 0.304], 1.594),
    ("s9n02 (11.9, B200)",   [0.137, 0.573, 0.480, 0.323, 0.419, 0.266], 2.119),
    ("s9n23 (8.99, B200)",   [0.158, 0.643, 0.563, 0.323, 0.490, 0.304], 2.391),
    ("s9n22 (8.17, B200)",   [0.245, 0.675, 0.582, 0.323, 0.534, 0.438], 2.707),
    ("s10n13w (31.8, B200)", [0.281, 0.565, 0.783, 0.346, 0.614, 0.503], 3.018),
    ("s10n02w (29.6, B200)", [0.283, 0.732, 0.783, 0.341, 0.923, 0.503], 3.495),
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
ax.set_xlim(0, 4.70)
ax.set_xlabel("B200 ns / atom-step (measured total, round ws10 V10b)", fontsize=8.5, color=INK2)
ax.set_title("LOUPT_WS V10b B200 kernel anatomy (new champions)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
ax.legend([Rectangle((0, 0), 1, 1, facecolor=c) for c in SEG_COLS], SEG_LABS,
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=7.0, ncol=2, handlelength=1.1)

handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="LOUPT_WS V10b: 2L B2-V (SIMT)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=PURPLE, markersize=11, label="LOUPT_WS V10b: 2L L=2 C=16 (TC)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markersize=7.5, label="LOUPT_WS V10b: 1L Sp=S C0=1 (TC)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markersize=7.5, label="LOUPT_WS V10b: 1L C0=4+dir (TC)"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=GREEN, markersize=7.5, label="V16 1L (baseline)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=INK2, markersize=6.5, label="2L36/kt6/2L40 anchors"),
    Line2D([0], [0], color=GRAY, lw=1.5, ls="--", label="Previous V9b front (ws9)"),
]
fig.suptitle("Loup-T Verified Pareto Frontier — LOUPT_WS V10b (4 Dec 2026, 100% Actual Measured B200 & A100)",
             y=0.985, fontsize=12.5, fontweight="bold", color=INK)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4,
           frameon=False, fontsize=8.3, columnspacing=1.3, handletextpad=0.5)

out = os.path.join(HERE, "pareto_3dec_h.png")
fig.subplots_adjust(top=0.845, bottom=0.08, left=0.045, right=0.985)
fig.savefig(out, dpi=180, facecolor=SURF)
print("wrote", out)
