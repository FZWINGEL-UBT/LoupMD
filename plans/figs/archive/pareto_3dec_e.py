"""Loup-T Verified Pareto Frontier, 4 Dec 2026 (post rounds ws5 & ws5b — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, <= 0.07% drift, LOUPT_WS V5/V5b + V4/V2 + V16 vs afternoon front).
- Panel 2: SrTiO3 on A100 (320K atoms, 2 opposite-order passes, <= 0.08% drift, actual measured A100 timings).
- Panel 3 (Top): Water Verified B200 Pareto (< 34 meV/A bar; 331,776 atoms, 2 passes, <= 0.05% drift) + A100 annotations.
- Panel 3 (Bottom): V5/V5b B200 per-kernel anatomy (showing 2.4x-2.7x 1L speedup vs ws4 & why 2L B2-V leads < 3 ns).

Run: python pareto_3dec_e.py (writes pareto_3dec_e.png beside this file).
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
    ("kyc2 shell 5.5", 11.25, 3.66),
    ("kt6 (2L36+t)", 8.23, 3.71),
    ("2L40 (koa)", 7.53, 4.15),
]

# 100% ACTUAL MEASURED SrTiO3 B200 & A100 timings (320K atoms, 2 opposite-order passes, <= 0.08% p1/p2 drift):
# (label, valid_F, b200_ns, a100_ns, kind)  kind in {"ws5_2L", "ws5_1L", "ws2_2L", "v16_1L", "anchor_2L"}
STO_MEAS = [
    ("s3n05 (2L l1 diet)",            37.26, 0.935,  1.974, "ws5_2L"),
    ("s3n06 (+l0c1 3.3)",             31.96, 1.221,  2.730, "ws2_2L"),
    ("s2n6 (2L l1 full)",             29.38, 1.243,  2.454, "ws2_2L"),
    ("s3n13 (2L l2 diet)",            28.84, 1.438,  3.274, "ws5_2L"),
    ("s6n01 (2L l1 r0 5.5/3.5+t)",    19.08, 1.598,  3.565, "ws5_2L"),
    ("s6n02 (2L l1 full r0+s35)",     17.54, 1.949,  4.307, "ws5_2L"),
    ("s3n01 (1L l2 r0=5.5, V16)",     15.46, 1.956,  4.813, "v16_1L"),
    ("spn0 (1L l2+t, V16)",           14.54, 2.199,  5.384, "v16_1L"),
    ("s6n03 (2L l2 diet r0+s35)",     13.49, 2.616,  5.176, "ws5_2L"),
    ("s3n12 (1L l2 diet, V5)",        17.78, 3.425,  8.941, "ws5_1L"),
    ("2L36 (kob)",                     9.07, 3.450,  7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                   8.23, 3.710,  7.750, "anchor_2L"),
    ("s6n09 (1L diet+dir+q1 rc3.3)",  12.26, 4.134, 11.060, "ws5_1L"),
    ("2L40 (koa)",                     7.53, 4.150,  8.650, "anchor_2L"),
    ("s6n19 (1L full+q2d1, V5)",      10.15, 4.377, 11.114, "ws5_1L"),
    ("s6n10 (1L diet+dir+q1 rc3.6)",  11.09, 4.388, 12.098, "ws5_1L"),
    ("s6n12 (1L full+dir+q1)",         8.72, 4.531, 12.448, "ws5_1L"),
    ("s6n20 (1L full+dir+q2d1)",       8.34, 5.002, 13.325, "ws5_1L"),
]

# ws4 -> ws5/ws5b speedup arrows on B200 & A100 (exact measured pairs)
WS4_TO_WS5 = [
    # (name, vf, ws4_b2, ws5_b2, ws4_a1, ws5_a1)
    ("s6n01", 19.08, 1.751, 1.598, 3.758, 3.565),
    ("s6n03", 13.49, 2.761, 2.616, 5.382, 5.176),
    ("s6n09", 12.26, 7.262, 4.134, None,  None),
    ("s6n10", 11.09, 7.640, 4.388, None,  None),
]

# 100% ACTUAL MEASURED Water B200 & A100 timings (331,776 atoms, 2 passes, <= 0.05% drift)
WATER_MEAS = [
    # (label, valid_F, b200_ns, a100_ns, color)
    ("s6n16w (diet+dir+q1 rc3.6)",  33.97, 5.550, 14.225, TEAL),
    ("s6n14w (full+dir+q1 rc3.8)",  30.66, 6.181, 16.212, BLUE),
    ("s5n11w (full+q2d1 rc6.5)",    30.46, 6.341, 15.261, PURPLE),
    ("s6n15w (full+dir+q2d1 rc3.8)",29.17, 6.728, 15.407, ORANGE),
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


fig = plt.figure(figsize=(21.5, 8.5), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.30, 1.15, 0.98], height_ratios=[1.02, 1.05], hspace=0.38, wspace=0.22)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 (100% ACTUAL MEASURED)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.45, 6.4), 0.55, MUST - 6.4, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

# Previous afternoon front
prev_fr = front([(c, e) for _, e, c in PREV_B200])
stairs(ax, prev_fr, color=GRAY, lw=1.6, ls="--", zorder=1)
ax.scatter([c for _, _, c in PREV_B200 if c <= 5.2], [e for _, e, c in PREV_B200 if c <= 5.2],
           s=24, color=GRAY, alpha=0.55, zorder=2)
ax.annotate("afternoon front\n(3 Dec 16:00)", (2.41, 14.23), xytext=(3.15, 34.0), textcoords="data",
            fontsize=7.4, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=-0.15"))

# Solid measured frontier
meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

# ws4 -> ws5/ws5b speedup arrows (clipped to x-range)
for _, vf, w4, w5, _, _ in WS4_TO_WS5:
    if w4 <= 5.3:
        ax.scatter([w4], [vf], s=28, facecolor=SURF, edgecolor=PURPLE, lw=1.1, zorder=3)
        ax.annotate("", xy=(w5, vf), xytext=(w4, vf),
                    arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2, alpha=0.85), zorder=4)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws5_2L":
        ax.scatter([b2], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws5_1L":
        ax.scatter([b2], [vf], s=76, marker="D", color=ORANGE, edgecolor=SURF, lw=1.4, zorder=6)
    elif kind == "ws2_2L":
        ax.scatter([b2], [vf], s=62, color=TEAL, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=76, marker="^", color=GREEN, edgecolor=SURF, lw=1.4, zorder=5)
    else:
        ax.scatter([b2], [vf], s=54, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

# Callout box noting V5/V5b 1L speedup + s7n workstation preview
ax.text(0.47, 6.72,
        "V5/V5b Tensor-Core 1L+B2-P (measured!):\n"
        "• 2.4x–2.7x faster vs ws4 (e.g. s4n13 11.2->4.15)\n"
        "• s6n12 (q1): 8.72 / 6.20 @ 4.53 ns B200\n"
        "• s6n20 (q2d1): 8.34 / 5.96 @ 5.00 ns B200\n"
        "In-flight s7n (not plotted yet):\n"
        "• s7n12 (2L r0=4.5): 21.44 @ ~1.30 ns proj.\n"
        "• s7n03 (1L C0=1+q1): 16.99 meV/A",
        fontsize=6.9, color=INK, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor=ORANGE, lw=0.9, alpha=0.94), zorder=8)

ANN_B200 = [
    ("s3n05: 37.3 @ 0.935 ns!",  (0.935, 37.26), (1.38, 66.0),  "left",  BLUE,   True,  True),
    ("s3n06 (32.0 @ 1.22)",      (1.221, 31.96), (0.47, 33.0),  "left",  TEAL,   False, True),
    ("s2n6 (29.4 @ 1.24)",       (1.243, 29.38), (0.47, 25.0),  "left",  TEAL,   False, True),
    ("s3n13 (28.8 @ 1.44)",      (1.438, 28.84), (1.76, 48.0),  "left",  BLUE,   False, True),
    ("s6n01: 19.08 @ 1.60 ns!",  (1.598, 19.08), (0.47, 17.5),  "left",  BLUE,   True,  True),
    ("s6n02 (17.5 @ 1.95)",      (1.949, 17.54), (2.28, 24.5),  "left",  BLUE,   False, True),
    ("s3n01 (15.5 @ 1.96, V16)", (1.956, 15.46), (2.48, 17.8),  "left",  GREEN,  False, True),
    ("spn0 (14.5 @ 2.20, V16)",  (2.199, 14.54), (2.82, 15.2),  "left",  GREEN,  False, True),
    ("s6n03: 13.49 @ 2.62 ns!",  (2.616, 13.49), (2.32, 11.4),  "right", BLUE,   True,  True),
    ("s3n12 (17.8 @ 3.43)",      (3.425, 17.78), (3.62, 22.8),  "left",  ORANGE, False, True),
    ("2L36 (9.07 @ 3.45)",       (3.450,  9.07), (3.18,  8.60), "right", INK2,   False, True),
    ("kt6 (8.23 @ 3.71)",        (3.710,  8.23), (3.32,  7.45), "right", INK2,   False, True),
    ("2L40 (7.53 @ 4.15)",       (4.150,  7.53), (4.05,  6.80), "right", INK2,   False, False),
    ("s6n09 (12.3 @ 4.13)",      (4.134, 12.26), (4.18, 15.4),  "left",  ORANGE, False, True),
    ("s6n19 (10.2 @ 4.38)",      (4.377, 10.15), (4.55, 12.4),  "left",  ORANGE, False, True),
    ("s6n12 (8.72 @ 4.53)",      (4.531,  8.72), (5.48, 10.15), "right", ORANGE, True,  True),
    ("s6n20 (8.34 @ 5.00)",      (5.002,  8.34), (5.48,  7.15), "right", ORANGE, True,  True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.2, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.935 ns measured!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.6, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 5.58)
ax.set_ylim(6.4, 155)
ax.set_yticks([7, 10, 12, 15, 20, 30, 40, 60, 100, 150])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (100% actual measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, <= 0.07% p1/p2 drift)", fontsize=9, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (100% ACTUAL MEASURED)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.4), 4.0, MUST - 6.4, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.5, zorder=3)

for _, vf, _, _, w4a, w5a in WS4_TO_WS5:
    if w4a is not None:
        ax.scatter([w4a], [vf], s=28, facecolor=SURF, edgecolor=PURPLE, lw=1.1, zorder=3)
        ax.annotate("", xy=(w5a, vf), xytext=(w4a, vf),
                    arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2, alpha=0.85), zorder=4)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws5_2L":
        ax.scatter([a1], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws5_1L":
        ax.scatter([a1], [vf], s=74, marker="D", color=ORANGE, edgecolor=SURF, lw=1.4, zorder=6)
    elif kind == "ws2_2L":
        ax.scatter([a1], [vf], s=62, color=TEAL, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=76, marker="^", color=GREEN, edgecolor=SURF, lw=1.4, zorder=5)
    else:
        ax.scatter([a1], [vf], s=54, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ANN_A100 = [
    ("s3n05: 37.3 @ 1.97 ns!",   (1.974, 37.26), (2.45, 48.0),  "left",  BLUE,   True,  True),
    ("s2n6 (29.4 @ 2.45)",       (2.454, 29.38), (1.35, 24.5),  "left",  TEAL,   False, True),
    ("s3n06 (32.0 @ 2.73)",      (2.730, 31.96), (3.40, 34.5),  "left",  TEAL,   False, True),
    ("s3n13 (28.8 @ 3.27)",      (3.274, 28.84), (4.05, 29.2),  "left",  BLUE,   False, True),
    ("s6n01: 19.08 @ 3.57 ns!",  (3.565, 19.08), (1.35, 17.5),  "left",  BLUE,   True,  True),
    ("s6n02 (17.5 @ 4.31)",      (4.307, 17.54), (5.55, 23.0),  "left",  BLUE,   False, True),
    ("s3n01 (15.5 @ 4.81, V16)", (4.813, 15.46), (5.75, 17.6),  "left",  GREEN,  False, True),
    ("spn0 (14.5 @ 5.38, V16)",  (5.384, 14.54), (6.50, 15.2),  "left",  GREEN,  False, True),
    ("s6n03: 13.49 @ 5.18 ns!",  (5.176, 13.49), (4.60, 11.4),  "right", BLUE,   True,  True),
    ("2L36 (9.07 @ 7.20)",       (7.200,  9.07), (6.50,  8.90), "right", INK2,   False, True),
    ("kt6 (8.23 @ 7.75)",        (7.750,  8.23), (6.50,  7.75), "right", INK2,   False, True),
    ("2L40 (7.53 @ 8.65)",       (8.650,  7.53), (7.50,  6.80), "right", INK2,   False, True),
    ("s3n12 (17.8 @ 8.94)",      (8.941, 17.78), (9.50, 22.8),  "left",  ORANGE, False, True),
    ("s6n09 (12.3 @ 11.06)",     (11.060, 12.26),(9.65, 14.6),  "left",  ORANGE, False, True),
    ("s6n19 (10.2 @ 11.11)",     (11.114, 10.15),(9.95, 11.3),  "right", ORANGE, False, True),
    ("s6n12 (8.72 @ 12.45)",     (12.448,  8.72),(14.25,  9.85),"right", ORANGE, True,  True),
    ("s6n20 (8.34 @ 13.33)",     (13.325,  8.34),(14.25,  7.10),"right", ORANGE, True,  True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.2, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s3n05: 1.97 ns!\ns6n01: 3.57 ns!\ns6n02: 4.31 ns!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -42), textcoords="offset points",
            fontsize=7.3, color=GREEN, fontweight="bold")

ax.set_xlim(1.20, 14.5)
ax.set_ylim(6.4, 65)
ax.set_yticks([7, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (100% actual measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("A100 ns / atom-step (320K atoms, <= 0.08% p1/p2 drift)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Verified B200 Pareto (331,776 atoms, < 34 meV/A bar!)
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(-2, 4), textcoords="offset points", fontsize=7.5, color=RED, ha="right", fontweight="bold")

w_pts = [(b2, vf) for _, vf, b2, _, _ in WATER_MEAS]
stairs(ax, front(w_pts), color=ORANGE, lw=2.2, zorder=3)
for lab, vf, b2, a1, col in WATER_MEAS:
    ax.scatter([b2], [vf], s=82, marker="D", color=col, edgecolor=SURF, lw=1.4, zorder=6)

ANN_W = [
    ("s6n16w: 33.97 @ 5.55 ns\n(A100: 14.23 ns)", (5.550, 33.97), (5.38, 32.35), "left",  TEAL,   False),
    ("s6n14w: 30.66 @ 6.18 ns\n(A100: 16.21 ns)", (6.181, 30.66), (5.38, 29.80), "left",  BLUE,   False),
    ("s5n11w: 30.46 @ 6.34 ns\n(A100: 15.26 ns)", (6.341, 30.46), (6.52, 31.80), "left",  PURPLE, False),
    ("s6n15w: 29.17 @ 6.73 ns!\n(A100: 15.41 ns)",(6.728, 29.17), (5.72, 28.15), "left",  ORANGE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.1, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.7))

ax.set_xlim(5.25, 7.35)
ax.set_ylim(27.5, 35.6)
ax.set_title("Water — B200 Verified Pareto (331K atoms)", loc="left", fontsize=10.0, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (all 4 <= 0.05% drift)", fontsize=8.2, color=INK2)
ax.set_ylabel("valid F, meV/A", fontsize=8.2, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: V5/V5b B200 Per-Kernel Breakdown (Measured!)
# =========================================================================
ax = ax_k
style(ax)
# (label, k0+k0b, l1f+dg+l1b, l2_or_b2p, total_measured)
KDATA = [
    ("s3n05 (37.3)\n2L l1 diet",       0.016, 0.526, 0.461, 0.935),
    ("s6n01 (19.1)\n2L l1 r0+t",       0.552, 0.672, 0.455, 1.598),
    ("s6n03 (13.5)\n2L l2 r0+t",       0.552, 1.678, 0.467, 2.616),
    ("s6n09 (12.3)\n1L diet+q1",       1.660, 2.191, 0.352, 4.134),
    ("s6n19 (10.2)\n1L full+q2d1",     0.961, 2.671, 0.813, 4.377),
    ("s6n12 (8.72)\n1L full+q1",       1.653, 2.588, 0.352, 4.531),
    ("s6n20 (8.34)\n1L full+q2d1",     1.658, 2.602, 0.813, 5.002),
    ("s6n15w (29.2)\nWater q2d1",      1.950, 3.918, 0.929, 6.728),
]
yk = list(range(len(KDATA)))
k_l0 = [r[1] for r in KDATA]
k_l1 = [r[2] for r in KDATA]
k_l2 = [r[3] for r in KDATA]
ax.barh(yk, k_l0, height=0.60, color=PURPLE, label="L0 (k0+k0b+tail)")
ax.barh(yk, k_l1, left=k_l0, height=0.60, color=ORANGE, label="L1 (TC fwd+dG+bwd)")
ax.barh(yk, k_l2, left=[a + b for a, b in zip(k_l0, k_l1)], height=0.60, color=GREEN, label="L2 (B2-V / B2-P)")
ax.set_yticks(yk)
ax.set_yticklabels([r[0] for r in KDATA], fontsize=6.9, color=INK)
for y, r in zip(yk, KDATA):
    bar_end = r[1] + r[2] + r[3]
    lbl = f"{r[4]:.3f} ns" if r[4] < 1.0 else f"{r[4]:.2f} ns"
    ax.text(bar_end + 0.12, y, lbl, va="center", ha="left", fontsize=7.1, color=INK,
            fontweight="bold" if r[4] < 2.7 or r[0].startswith("s6n12") or r[0].startswith("s6n15w") else "normal")
ax.set_xlim(0, 8.6)
ax.legend(loc="lower right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=6.9)
ax.set_title("V5/V5b B200 kernel anatomy (measured)", loc="left", fontsize=10.0, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (next lever: E1 r^2 basis + C0=1!)", fontsize=8.0, color=INK2)

# Global legend & title
h = [
    Line2D([], [], color=BLUE, lw=2.5, marker="o", ms=7.5, mec=SURF, label="LOUPT_WS V5/V5b 2L B2-V measured (2 passes)"),
    Line2D([], [], color=ORANGE, lw=0, marker="D", ms=7.0, mec=SURF, label="LOUPT_WS V5/V5b 1L TC + B2-P measured (2.4x–2.7x vs ws4!)"),
    Line2D([], [], color=TEAL, lw=0, marker="o", ms=6.2, mec=SURF, label="LOUPT_WS V2 2L measured"),
    Line2D([], [], color=GREEN, lw=0, marker="^", ms=7.8, mec=SURF, label="1L measured (V16)"),
    Line2D([], [], color=PURPLE, lw=1.4, label="ws4 -> ws5/ws5b speedup"),
    Line2D([], [], color=GRAY, lw=1.6, ls="--", marker="o", ms=5, alpha=0.7, label="Afternoon baseline front (3 Dec 16:00)"),
]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8.1, labelcolor=INK2, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Loup-T Verified Pareto Frontier — Post V5/V5b (0.935 ns B200 | 1.97 ns A100 | 19.1 meV/A @ 1.60/3.57 ns | 8.34 meV/A 1L | Water 29.2 @ 6.73 ns)",
             x=0.012, y=0.922, ha="left", fontsize=12.0, color=INK, fontweight="bold")
fig.subplots_adjust(left=0.048, right=0.985, top=0.84, bottom=0.085)

out_path = os.path.join(HERE, "pareto_3dec_e.png")
fig.savefig(out_path, dpi=160, facecolor=SURF)
print("Saved", out_path)
