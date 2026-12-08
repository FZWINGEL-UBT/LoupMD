"""Loup-T Pareto front, 3 Dec 2026 (post round ws4 — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, LOUPT_WS V4 + V2 + V16 vs afternoon front).
- Panel 2: SrTiO3 on A100 (320K atoms, 2 opposite-order passes, actual measured A100 timings).
- Panel 3: (Top) Water accuracy breakthroughs (< 34 meV/A bar); (Bottom) ws4 B200 per-kernel anatomy showing
           why 2L B2-V is 0.935-2.76 ns while 1L+B2-P (B2-P itself = 0.355 ns!) is bottlenecked by SIMT c4_l2 (V5 target!).

Run: python pareto_3dec_d.py (writes pareto_3dec_d.png beside this file).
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

# 100% ACTUAL MEASURED B200 & A100 timings (320K atoms, 2 opposite-order passes, <= 0.12% p1/p2 drift):
# (label, valid_F, b200_ns, a100_ns, kind)  kind in {"ws4_2L", "ws2_2L", "v16_1L", "anchor_2L"}
STO_MEAS = [
    ("s3n05 (2L l1 diet)",         37.26, 0.935, 2.013, "ws4_2L"),
    ("s3n06 (+l0c1 3.3)",          31.96, 1.221, 2.730, "ws2_2L"),
    ("s2n6 (2L l1 full)",          29.38, 1.243, 2.454, "ws2_2L"),
    ("s3n13 (2L l2 diet)*",        28.84, 1.438, 3.274, "ws4_2L"),
    ("s6n01 (2L l1 r0 5.5/3.5+t)", 19.08, 1.751, 3.758, "ws4_2L"),
    ("s3n01 (1L l2 r0=5.5, V16)",  15.46, 1.956, 4.813, "v16_1L"),
    ("s6n02 (2L l1 full r0+s35)",  17.54, 2.051, 4.307, "ws4_2L"),
    ("spn0 (1L l2+t, V16)",        14.54, 2.199, 5.384, "v16_1L"),
    ("s6n03 (2L l2 diet r0+s35)",  13.49, 2.761, 5.382, "ws4_2L"),
    ("2L36 (kob)",                  9.07, 3.450, 7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                8.23, 3.710, 7.750, "anchor_2L"),
    ("2L40 (koa)",                  7.53, 4.150, 8.650, "anchor_2L"),
]

# Previous ws2 parents (to show ws4 speedup + free r0-short gain arrows)
WS2_PARENTS = [
    ("s4n04 (ws2)", 20.33, 2.022, 4.339, 19.08, 1.751, 3.758),
    ("s4n03 (ws2)", 18.24, 2.333, 4.853, 17.54, 2.051, 4.307),
    ("s4n02 (ws2)", 14.35, 3.063, 6.000, 13.49, 2.761, 5.382),
]

# Newly-trained 1L + B2-P accuracy breakthroughs (horizontal markers; B2-P q1 = 0.355 ns measured, awaiting V5 TC L1!)
B2P_MARKS = [
    ("s6n12 (1L+dir+B2-P q1): 8.72 / 6.20",  8.72, RED),
    ("s5n04 (1L+B2-P q2d1): 10.57 / 7.78",  10.57, ORANGE),
    ("s6n10 (diet+B2-P q1): 11.09 / 8.02",  11.09, PURPLE),
    ("s6n09 (rc3.3 diet B2-P): 12.26",      12.26, TEAL),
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


fig = plt.figure(figsize=(21.0, 8.2), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.30, 1.15, 0.95], height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.22)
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
ax.scatter([c for _, _, c in PREV_B200 if c <= 4.3], [e for _, e, c in PREV_B200 if c <= 4.3],
           s=26, color=GRAY, alpha=0.6, zorder=2)
ax.annotate("kyc2 shell\n11.25 @ 3.66", (3.66, 11.25), xytext=(6, 10), textcoords="offset points",
            fontsize=7.2, color=GRAY, ha="left")
ax.annotate("afternoon front\n(3 Dec 16:00)", (2.41, 14.23), xytext=(2.90, 31.0), textcoords="data",
            fontsize=7.5, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=-0.15"))

# Solid measured frontier
meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

# Show ws2 -> ws4 improvement arrows for s4n04->s6n01, s4n03->s6n02, s4n02->s6n03
for _, pvf, pb2, _, cvf, cb2, _ in WS2_PARENTS:
    ax.scatter([pb2], [pvf], s=32, facecolor=SURF, edgecolor=GRAY, lw=1.2, zorder=3)
    ax.annotate("", xy=(cb2, cvf), xytext=(pb2, pvf),
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2, alpha=0.8), zorder=4)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws4_2L":
        ax.scatter([b2], [vf], s=82, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws2_2L":
        ax.scatter([b2], [vf], s=64, color=TEAL, edgecolor=SURF, lw=1.4, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=78, marker="^", color=GREEN, edgecolor=SURF, lw=1.5, zorder=5)
    else:
        ax.scatter([b2], [vf], s=54, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

# Horizontal right-edge markers for new 1L + B2-P accuracy champions (awaiting V5 TC L1)
for txt, vf, col in B2P_MARKS:
    ax.plot([0.45, 0.72], [vf, vf], color=col, lw=1.6, ls=":", zorder=2)
ax.text(0.46, 6.75,
        "New 1L + B2-P accuracy (trained!):\n"
        "• s6n12 (r0 5.5+dir+q1): 8.72 / 6.20\n"
        "• s5n04 (r0 5.5+q2d1): 10.57 / 7.78\n"
        "• s6n10 (diet+dir+q1): 11.09 / 8.02\n"
        "• s6n09 (rc3.3 diet q1): 12.26 / 8.78\n"
        "B2-P q1 = 0.355 ns B200 (measured!);\n"
        "SIMT c4_l2 bottleneck -> V5 TC next!",
        fontsize=7.1, color=INK, va="bottom",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fff7ed", edgecolor=ORANGE, lw=0.9, alpha=0.95), zorder=8)

ANN_B200 = [
    ("s3n05: 37.3 @ 0.935 ns!",   (0.935, 37.26), (1.35, 62.0),  "left",  BLUE,   True,  True),
    ("s3n06 (32.0 @ 1.22)",       (1.221, 31.96), (0.48, 33.5),  "left",  TEAL,   False, True),
    ("s2n6 (29.4 @ 1.24)",        (1.243, 29.38), (0.48, 25.5),  "left",  TEAL,   False, True),
    ("s3n13* (28.8 @ 1.44)",      (1.438, 28.84), (1.68, 46.5),  "left",  BLUE,   False, True),
    ("s6n01: 19.08 @ 1.751 ns!",  (1.751, 19.08), (0.48, 17.8),  "left",  BLUE,   True,  True),
    ("s3n01 (15.5 @ 1.96, V16)",  (1.956, 15.46), (2.45, 16.3),  "left",  GREEN,  False, True),
    ("s6n02 (17.5 @ 2.05)",       (2.051, 17.54), (2.45, 22.8),  "left",  BLUE,   False, True),
    ("spn0 (14.5 @ 2.20, V16)",   (2.199, 14.54), (2.78, 14.4),  "left",  GREEN,  False, True),
    ("s6n03: 13.49 @ 2.76 ns!",   (2.761, 13.49), (2.52, 11.3),  "right", BLUE,   True,  True),
    ("2L36 (9.07 @ 3.45)",        (3.450,  9.07), (3.32,  8.15), "right", INK2,   False, False),
    ("kt6 (8.23 @ 3.71)",         (3.710,  8.23), (3.80,  8.90), "left",  INK2,   False, False),
    ("2L40 (7.53 @ 4.15)",        (4.150,  7.53), (4.05,  6.85), "right", INK2,   False, False),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.5, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.8, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.935 ns in ws4!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.8, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 4.45)
ax.set_ylim(6.4, 155)
ax.set_yticks([7, 10, 12, 15, 20, 30, 40, 60, 100, 150])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (100% actual measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, <= 0.1% p1/p2 drift)", fontsize=9, color=INK2)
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

for _, pvf, _, pa1, cvf, _, ca1 in WS2_PARENTS:
    ax.scatter([pa1], [pvf], s=32, facecolor=SURF, edgecolor=GRAY, lw=1.2, zorder=3)
    ax.annotate("", xy=(ca1, cvf), xytext=(pa1, pvf),
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2, alpha=0.8), zorder=4)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws4_2L":
        ax.scatter([a1], [vf], s=82, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws2_2L":
        ax.scatter([a1], [vf], s=64, color=TEAL, edgecolor=SURF, lw=1.4, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=78, marker="^", color=GREEN, edgecolor=SURF, lw=1.5, zorder=5)
    else:
        ax.scatter([a1], [vf], s=54, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ANN_A100 = [
    ("s3n05: 37.3 @ 2.01 ns!",   (2.013, 37.26), (2.35, 45.5),  "left",  BLUE,   True,  True),
    ("s2n6 (29.4 @ 2.45)",       (2.454, 29.38), (1.42, 25.5),  "left",  TEAL,   False, True),
    ("s3n06 (32.0 @ 2.73)",      (2.730, 31.96), (3.15, 34.0),  "left",  TEAL,   False, True),
    ("s3n13* (28.8 @ 3.27)",     (3.274, 28.84), (3.75, 29.5),  "left",  BLUE,   False, True),
    ("s6n01: 19.08 @ 3.76 ns!",  (3.758, 19.08), (1.42, 18.2),  "left",  BLUE,   True,  True),
    ("s6n02: 17.54 @ 4.31 ns",   (4.307, 17.54), (5.25, 21.5),  "left",  BLUE,   False, True),
    ("s3n01 (15.5 @ 4.81, V16)", (4.813, 15.46), (5.45, 16.5),  "left",  GREEN,  False, True),
    ("spn0 (14.5 @ 5.38, V16)",  (5.384, 14.54), (6.15, 14.6),  "left",  GREEN,  False, True),
    ("s6n03: 13.49 @ 5.38 ns!",  (5.382, 13.49), (5.90, 12.1),  "left",  BLUE,   True,  True),
    ("2L36 (9.07 @ 7.20)",       (7.200,  9.07), (7.10,  8.15), "right", INK2,   False, False),
    ("kt6 (8.23 @ 7.75)",        (7.750,  8.23), (7.85,  8.90), "left",  INK2,   False, False),
    ("2L40 (7.53 @ 8.65)",       (8.650,  7.53), (8.55,  6.85), "right", INK2,   False, False),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.5, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.8, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s3n05: 2.01 ns\ns6n01: 3.76 ns\ns6n02: 4.31 ns!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -42), textcoords="offset points",
            fontsize=7.5, color=GREEN, fontweight="bold")

ax.set_xlim(1.25, 9.2)
ax.set_ylim(6.4, 65)
ax.set_yticks([7, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (100% actual measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("A100 ns / atom-step (320K atoms, <= 0.1% p1/p2 drift)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Accuracy Progress (< 34 meV/A bar)
# =========================================================================
ax = ax_w
style(ax)
WATER_BARS = [
    ("kx15 (rc3.6+t)",         39.18, GRAY),
    ("kx14 (rc4.0+t)",         35.11, GRAY),
    ("kx16 (rc4.5+t)",         32.34, TEAL),
    ("s4n15 (1L r55+dir+t)",   32.06, BLUE),
    ("s6n13 (+r0s 3.5)",       31.52, PURPLE),
    ("s6n14 (5.5+dir+B2-P q1)",30.66, ORANGE),
    ("s5n11 (B2-P q2d1)*",     30.46, GREEN),
]
ys = list(range(len(WATER_BARS)))
vals = [v for _, v, _ in WATER_BARS]
cols = [c for _, _, c in WATER_BARS]
bars = ax.barh(ys, vals, height=0.64, color=cols, alpha=0.88, edgecolor=SURF, lw=0.8)
ax.set_yticks(ys)
ax.set_yticklabels([n for n, _, _ in WATER_BARS], fontsize=7.6, color=INK)
ax.axvline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=4)
ax.annotate("water bar 34.0", (WATER_BAR, 0.90), xycoords=("data", "axes fraction"),
            xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=RED, fontweight="bold")
for y, v in zip(ys, vals):
    ax.text(v + 0.3, y, f"{v:.2f}", va="center", ha="left", fontsize=7.6, color=INK,
            fontweight="bold" if v < 31.0 else "normal")
ax.set_xlim(25, 42.5)
ax.set_title("Water valid F (meV/A; *0/2 blown 300K MD)", loc="left", fontsize=10.0, color=INK, fontweight="bold")
ax.set_xlabel("valid force RMSE, meV/A (s6n14/15 B2-P+dir training!)", fontsize=8.2, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: ws4 B200 Per-Kernel Breakdown (Diagnosing V5 Target!)
# =========================================================================
ax = ax_k
style(ax)
# (label, k0+k0b, l1f+dg+l1b, l2_or_b2p)
KDATA = [
    ("s3n05 (37.3)\n2L l1 diet",       0.000, 0.534, 0.467),
    ("s6n01 (19.1)\n2L l1 r0+t",       0.705, 0.675, 0.461),
    ("s6n03 (13.5)\n2L l2 r0+t",       0.709, 1.679, 0.467),
    ("s6n07 (16.5)\n1L l1+dir+q1",     2.784, 1.962, 0.355),
    ("s6n10 (11.1)\ndiet+dir+q1",      2.774, 4.446, 0.355),
    ("s5n04 (10.6)\nfull+q2d1",        1.465, 8.390, 0.816),
]
yk = list(range(len(KDATA)))
k_l0 = [r[1] for r in KDATA]
k_l1 = [r[2] for r in KDATA]
k_l2 = [r[3] for r in KDATA]
ax.barh(yk, k_l0, height=0.58, color=PURPLE, label="L0 (k0+k0b+tail)")
ax.barh(yk, k_l1, left=k_l0, height=0.58, color=ORANGE, label="L1 (fwd+dG+bwd)")
ax.barh(yk, k_l2, left=[a + b for a, b in zip(k_l0, k_l1)], height=0.58, color=GREEN, label="L2 (B2-V / B2-P!)")
ax.set_yticks(yk)
ax.set_yticklabels([r[0] for r in KDATA], fontsize=7.2, color=INK)
for y, r in zip(yk, KDATA):
    tot = r[1] + r[2] + r[3]
    note = f"{tot:.2f} ns" if tot < 4.0 else f"{tot:.2f} ns (B2-P={r[3]:.2f}!)"
    ax.text(tot + 0.15, y, note, va="center", ha="left", fontsize=7.1, color=INK, fontweight="bold" if tot < 3.0 else "normal")
ax.set_xlim(0, 14.8)
ax.legend(loc="lower right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=7.1)
ax.set_title("ws4 B200 kernel anatomy -> V5 target", loc="left", fontsize=10.0, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (SIMT c4_l2 dominates 1L; V5 TC cuts it ~8x!)", fontsize=8.0, color=INK2)

# Global legend & title
h = [
    Line2D([], [], color=BLUE, lw=2.5, marker="o", ms=7.5, mec=SURF, label="LOUPT_WS V4 measured (round ws4, 2 passes)"),
    Line2D([], [], color=TEAL, lw=0, marker="o", ms=6.5, mec=SURF, label="LOUPT_WS V2 measured (round ws2)"),
    Line2D([], [], color=GREEN, lw=0, marker="^", ms=8, mec=SURF, label="1L measured (V16)"),
    Line2D([], [], color=PURPLE, lw=1.4, label="ws2 -> ws4 speedup + free --r0-short 3.5 gain"),
    Line2D([], [], color=GRAY, lw=1.6, ls="--", marker="o", ms=5, alpha=0.7, label="Afternoon baseline front (3 Dec 16:00)"),
]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8.3, labelcolor=INK2, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Loup-T Verified Pareto Frontier — Post Round ws4 (0.935 ns B200 | 19.1 meV/A @ 1.75 ns B200 & 3.76 ns A100 | 8.72 meV/A 1L+B2-P!)",
             x=0.012, y=0.922, ha="left", fontsize=12.6, color=INK, fontweight="bold")
fig.subplots_adjust(left=0.05, right=0.985, top=0.84, bottom=0.09)

out_path = os.path.join(HERE, "pareto_3dec_d.png")
fig.savefig(out_path, dpi=160, facecolor=SURF)
print("Saved", out_path)
