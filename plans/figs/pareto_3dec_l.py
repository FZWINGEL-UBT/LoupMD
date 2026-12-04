"""Loup-T Verified Pareto Frontier, 4 Dec 2026 (post Modal round ws14 — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, <= 0.27% drift; LOUPT_WS V14b vs V12c & afternoon baselines).
  * s12b09_r2 = 7.44 / 5.21 meV/A @ 2.878 ns B200 (all-time SrTiO3 record, 1.44x faster & more accurate than 2L40 7.53 @ 4.15!).
  * s12b12_r2 (NEW!) = 8.16 / 5.72 @ 2.460 ns B200 (crushes s10n11 8.18 @ 2.585 by -0.125 ns!).
  * s12b11_r2 (NEW!) = 9.21 / 6.53 @ 2.288 ns B200!
  * s12b10_r2 (NEW!) = 9.76 / 6.88 @ 2.243 ns B200 (matches s10n10 speed on A100-PCIe: 5.155 vs 5.158 ns!).
  * s10n08_r2 (<20 champ) = 18.86 @ 1.519 ns B200 | s8n02 = 20.80 @ 1.378 ns!
  * s13n08_r2 (NEW!) = 29.93 @ 1.188 ns | s12b14_r2 (NEW!) = 30.30 @ 1.048 ns | s10n06 = 32.11 @ 1.019 ns!
  * Sub-1 ns: s8n01 = 35.71 @ 0.923 ns (ws12) | s10n05 = 35.32 @ 0.943 ns (ws14)!
- Panel 2: SrTiO3 on A100 (320K atoms, 2 passes; SKUs explicitly noted: A100-SXM4-80GB ws12, A100-SXM4-40GB ws13, A100-80GB-PCIe ws14).
  * s12b10_r2 = 9.76 @ 5.155 ns A100-80GB-PCIe (faster than s10n10 5.158 on same PCIe card; s10n10 = 4.922 on SXM4-80GB!).
  * s12b12_r2 = 8.16 @ 5.739 ns A100-80GB-PCIe (beats s10n11 5.901 SXM4-80GB even on slower PCIe!).
  * s10n08_r2 = 18.86 @ 3.333 ns A100-80GB-PCIe (beats ws12 3.374 even on slower PCIe!).
- Panel 3 (Top): Water Verified B200 & A100 Pareto (< 34 meV/A bar; 331,776 atoms, <= 0.14% drift).
  * MASSIVE V14 BREAKTHROUGH: s12b06w (NO-L0 rc4.2, PACK8+!HAS_HI+8blk/SM HFMA2=1) = 33.26 @ 1.998 ns B200 / 4.287 ns A100-PCIe!
    FIRST Water model under 34 meV/A to BREAK 2.000 ns on B200 (-0.196 ns vs ws13) and 4.3 ns on A100 (-0.440 ns vs ws13)!
  * s11n21w (NO-dir rc3.2) = 31.90 @ 2.577 ns B200 / 5.927 ns A100-40GB!
  * s11n20w (NO-dir rc3.3) = 31.30 @ 2.623 ns B200 / 5.995 ns A100-40GB!
  * s10n02w (<30 record) = 29.62 @ 3.252 ns B200 / 7.512 ns A100-40GB!
- Panel 3 (Bottom): Verified B200 kernel anatomy across V14 champions (highlighting s12b06w l1f 0.700 -> 0.519 ns!).

Run: uv run --with matplotlib python pareto_3dec_l.py (writes pareto_3dec_l.png beside this file).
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

# Afternoon baseline measured B200 frontier (pareto_3dec_b)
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

# Previous V12c/V13 measured frontier (through round ws13)
PREV_WS13_B200 = [
    (0.923, 35.71), (0.945, 35.32), (1.020, 32.11), (1.307, 28.19),
    (1.390, 20.80), (1.529, 18.86), (1.833, 17.55), (1.887, 16.81),
    (2.048, 11.89), (2.123, 11.47), (2.172, 10.97),
    (2.201, 10.53), (2.361, 8.64),  (2.585, 8.18),  (2.675, 7.65), (2.904, 7.44),
]
PREV_WS13_A100 = [
    (1.805, 35.71), (1.856, 35.32), (2.029, 32.11), (2.653, 28.19),
    (3.037, 20.80), (3.374, 18.86), (3.898, 17.55), (4.032, 16.81),
    (4.624, 11.89), (4.702, 11.47), (4.869, 10.97), (4.922, 10.53),
    (5.294, 8.64),  (5.901, 8.18),  (6.106, 7.65),  (6.661, 7.44),
]

# 100% ACTUAL MEASURED SrTiO3 B200 & A100 timings (best verified from ws12 SXM4-80GB, ws13 SXM4-40GB, ws14 PCIe-80GB)
# (label, valid_F, b200_ns, a100_ns, kind)
STO_MEAS = [
    # LOUPT_WS 2L B2-V (SIMT)
    ("s8n01_r2 (2L l1 nol0 H2=8)",              35.71, 0.923,  1.805, "ws_2L"),
    ("s10n05_r2 (2L l1 nol0 H2=16, V14)",       35.32, 0.943,  1.856, "ws_2L"),
    ("s10n06_r2 (2L l1 nol0 3.6/3.4, V14)",     32.11, 1.019,  2.029, "ws_2L"),
    ("s12b14_r2 (2L l1 nol0 3.8/3.4, V14!)",    30.30, 1.048,  2.182, "ws_2L_new"),
    ("s13n08_r2 (2L l1 nol0+t42, V14!)",        29.93, 1.188,  2.499, "ws_2L_new"),
    ("s11n02_r2 (2L l1 nol0+t55)",              28.19, 1.307,  2.653, "ws_2L"),
    ("s8n02_r2 (2L l1 r0=4.5, V14)",            20.80, 1.378,  3.037, "ws_2L"),
    ("s10n08_r2 (2L l1+dir r0=4.5, V14!)",      18.86, 1.519,  3.333, "ws_2L"),
    ("s10n09_r2 (2L l1 C=16 r0=4.5, V13)",      17.55, 1.833,  3.898, "ws_2L"),
    ("s8n04_r2 (2L l1 C=16 r0=5.5, V13)",       16.81, 1.887,  4.032, "ws_2L"),
    # LOUPT_WS 2L L=2 C=16 (TC)
    ("s9n02_r2 (2L l2 C=16 r0=4.5)",            11.89, 2.048,  4.624, "ws_2L_tc"),
    ("s11n07_r2 (2L l2 3.3/3.2 r0=4.0)",        11.47, 2.123,  4.702, "ws_2L_tc"),
    ("s12b13_r2 (2L l2 3.3/3.2 r0=4.5 H2=8)",   10.67, 2.183,  5.090, "ws_2L_tc"),
    ("s10n10_r2 (2L l2 3.3/3.2 r0=4.5 H2=16)",  10.53, 2.201,  4.922, "ws_2L_tc"),
    ("s12b10_r2 (2L l2 3.5/3.3 r0=4.0, V14!)",   9.76, 2.243,  5.155, "ws_2L_rec"),
    ("s12b11_r2 (2L l2 3.6/3.4 r0=4.0, V14!)",   9.21, 2.288,  5.347, "ws_2L_rec"),
    ("s10n20_r2 (2L l2 3.6/3.4 r0=4.5 H2=16)",   8.64, 2.361,  5.294, "ws_2L_tc"),
    ("s12b12_r2 (2L l2 3.8/3.6 r0=4.5, V14!)",   8.16, 2.460,  5.739, "ws_2L_rec"),
    ("s10n19_r2 (2L l2 3.8/3.6 r0=5.5 H2=16)",   7.65, 2.675,  6.106, "ws_2L_tc"),
    ("s12b09_r2 (2L l2 4.0/3.8 r0=5.5, V14!)",   7.44, 2.878,  6.661, "ws_2L_rec"),
    # LOUPT_WS 1L + B2-P (Sp=3 C0=1 & Sp=0 C0=4)
    ("s10n01_r2 (1L l2+dir l0=6 nb2=8)",         9.50, 2.458,  5.938, "ws_1L_c1"),
    ("s8n08_r2 (1L C0=4+dir q1, ws9)",           8.70, 4.480, 11.784, "ws_1L_c4"),
    ("s8n24_r2 (1L C0=4+dir q2d1, ws9)",         8.44, 4.845, 12.307, "ws_1L_c4"),
    # Older anchors & V16 (for reference)
    ("s3n01 (1L l2 r0=5.5, V16)",               15.46, 1.956,  4.813, "v16_1L"),
    ("2L36 (kob)",                               9.07, 3.450,  7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                             8.23, 3.710,  7.750, "anchor_2L"),
    ("2L40 (koa)",                               7.53, 4.150,  8.650, "anchor_2L"),
]

# 100% ACTUAL MEASURED Water B200 & A100 timings (best verified from ws12 SXM4-80GB, ws13 SXM4-40GB, ws14 PCIe-80GB)
WATER_MEAS = [
    # (label, valid_F, b200_ns, a100_ns, kind, color)
    ("s11n23w (1L NO-L0 rc4.0, V14!)",          34.38, 1.893,  4.051, "1L_nol0",   GREEN),
    ("s12b06w (1L NO-L0 rc4.2, V14!)",          33.26, 1.998,  4.287, "1L_nol0_w", RED),
    ("s11n21w (1L rc3.2 NO-dir, V14!)",         31.90, 2.577,  5.927, "1L_nodir",  BLUE),
    ("s11n20w (1L rc3.3 NO-dir, V12/V13)",      31.30, 2.623,  5.995, "1L_nodir",  BLUE),
    ("s11n10w (1L rc3.6 q1)",                   32.92, 2.751,  6.488, "1L_q1",     TEAL),
    ("s10n13w (1L rc3.3+dir l0=6)",             31.84, 2.783,  6.444, "1L_c1",     BLUE),
    ("s12b16w (1L rc3.6 NO-dir DIET, V14)",     33.39, 2.797,  6.421, "1L_c1",     TEAL),
    ("s10n14w (1L rc3.4+dir)",                  31.36, 2.884,  6.824, "1L_c1",     BLUE),
    ("s10n15w (1L rc3.6+dir)",                  30.36, 3.055,  7.191, "1L_c1",     BLUE),
    ("s10n12w (2L 3.6/3.4+dir H2=16)",          31.51, 3.176,  7.238, "2L_tc",     PURPLE),
    ("s10n02w (1L rc3.8+dir)",                  29.62, 3.252,  7.512, "1L_c1",     BLUE),
    ("s6n15w (1L C0=4+dir, ws8)",               29.17, 6.759, 15.651, "1L_c4",     ORANGE),
    ("s6n16w (prev ws5b C0=4+dir)",             33.97, 5.550, 14.225, "old",       GRAY),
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


fig = plt.figure(figsize=(23.2, 9.6), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.30, 1.18, 1.08], height_ratios=[1.06, 1.04], hspace=0.42, wspace=0.22)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 (100% ACTUAL MEASURED, THROUGH ROUND ws14)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.42, 6.4), 0.58, MUST - 6.4, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

stairs(ax, front([(c, e) for _, e, c in PREV_B200]), color=GRAY, lw=1.2, ls=":", zorder=1)
stairs(ax, front(PREV_WS13_B200), color=GRAY, lw=1.4, ls="--", zorder=2)
ax.annotate("prev V13 front\n(round ws13)", (2.585, 8.18), xytext=(3.55, 13.8), textcoords="data",
            fontsize=7.2, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=0.18"))

meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([b2], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws_2L_new":
        ax.scatter([b2], [vf], s=108, color=RED, edgecolor=SURF, lw=1.4, zorder=7)
    elif kind == "ws_2L_rec":
        ax.scatter([b2], [vf], s=172, marker="*", color=RED, edgecolor=SURF, lw=0.9, zorder=8)
    elif kind == "ws_2L_tc":
        ax.scatter([b2], [vf], s=120, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws_1L_c1":
        ax.scatter([b2], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws_1L_c4":
        ax.scatter([b2], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([b2], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ax.text(2.38, 86.0,
        "Verified V14b breakthroughs (round ws14):\n"
        "• s12b09 (RECORD!): 7.44 / 5.21 @ 2.878 ns B200 (1.44x vs 2L40)\n"
        "• s12b12 (NEW!): 8.16 / 5.72 @ 2.460 ns B200 (-0.125 vs s10n11!)\n"
        "• s12b10 (NEW!): 9.76 / 6.88 @ 2.243 ns B200 (5.155 A100-PCIe!)\n"
        "• s10n08 (<20 champ): 18.86 @ 1.519 ns B200 / 3.333 A100-PCIe\n"
        "• s12b14 (NEW!): 30.30 @ 1.048 ns | s13n08: 29.93 @ 1.188 ns\n"
        "• Sub-1 ns: s8n01 35.7 @ 0.923 | s10n05 35.3 @ 0.943 ns",
        fontsize=6.45, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5", edgecolor=RED, lw=0.9, alpha=0.95), zorder=8)

ANN_B200 = [
    ("s8n01: 35.7 @ 0.923 ns!", (0.923, 35.71), (1.14, 70.0),  "left",  BLUE,   True,  True),
    ("s10n05: 35.3 @ 0.943!!",  (0.943, 35.32), (1.42, 53.0),  "left",  BLUE,   True,  True),
    ("s10n06: 32.1 @ 1.019",    (1.019, 32.11), (1.46, 38.5),  "left",  BLUE,   True,  True),
    ("s12b14: 30.3 @ 1.048!!",  (1.048, 30.30), (1.56, 31.8),  "left",  RED,    True,  True),
    ("s13n08: 29.9 @ 1.188!",   (1.188, 29.93), (1.72, 26.8),  "left",  RED,    True,  True),
    ("s8n02: 20.8 @ 1.378 ns!", (1.378, 20.80), (0.46, 23.6),  "left",  BLUE,   True,  True),
    ("s10n08: 18.9 @ 1.519!!",  (1.519, 18.86), (0.46, 18.2),  "left",  BLUE,   True,  True),
    ("s10n09: 17.6 @ 1.83",     (1.833, 17.55), (0.46, 14.4),  "left",  BLUE,   False, True),
    ("s9n02: 11.9 @ 2.05",      (2.048, 11.89), (2.68, 15.8),  "left",  PURPLE, True,  True),
    ("s10n10: 10.5 @ 2.20",     (2.201, 10.53), (2.82, 12.1),  "left",  PURPLE, True,  True),
    ("s12b10: 9.76 @ 2.24!!",   (2.243,  9.76), (1.72, 11.2),  "right", RED,    True,  True),
    ("s12b11: 9.21 @ 2.29!",    (2.288,  9.21), (1.72,  9.70), "right", RED,    True,  True),
    ("s10n20: 8.64 @ 2.36",     (2.361,  8.64), (1.72,  8.50), "right", PURPLE, True,  True),
    ("s12b12: 8.16 @ 2.46!!",   (2.460,  8.16), (1.72,  7.48), "right", RED,    True,  True),
    ("s10n19: 7.65 @ 2.68",     (2.675,  7.65), (1.72,  6.66), "right", PURPLE, True,  True),
    ("s12b09: 7.44 @ 2.88!!",   (2.878,  7.44), (3.12,  6.72), "left",  RED,    True,  True),
    ("s10n01 (9.50 @ 2.46)",    (2.458,  9.50), (3.10, 10.05), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 3.45)",      (3.450,  9.07), (3.68,  8.95), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 3.71)",       (3.710,  8.23), (3.95,  8.00), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 4.15)",      (4.150,  7.53), (4.32,  7.22), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 4.48)",     (4.480,  8.70), (5.28, 10.50), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 4.85)",     (4.845,  8.44), (5.28,  7.85), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.65, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.923 & 0.943 ns!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.5, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 5.32)
ax.set_ylim(6.30, 90)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60, 80])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (LOUPT_WS V14b, 100% measured)", loc="left", fontsize=11.3, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, 2 passes, <= 0.27% drift)", fontsize=8.8, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (100% ACTUAL MEASURED, SKUs EXPLICITLY NOTED)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.30), 4.0, MUST - 6.30, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front(PREV_WS13_A100), color=GRAY, lw=1.4, ls="--", zorder=2)
meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.5, zorder=3)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([a1], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws_2L_new":
        ax.scatter([a1], [vf], s=108, color=RED, edgecolor=SURF, lw=1.4, zorder=7)
    elif kind == "ws_2L_rec":
        ax.scatter([a1], [vf], s=172, marker="*", color=RED, edgecolor=SURF, lw=0.9, zorder=8)
    elif kind == "ws_2L_tc":
        ax.scatter([a1], [vf], s=120, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws_1L_c1":
        ax.scatter([a1], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws_1L_c4":
        ax.scatter([a1], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([a1], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ANN_A100 = [
    ("s8n01: 35.7 @ 1.81 ns!",        (1.805, 35.71), (2.25, 51.0),  "left",  BLUE,   True,  True),
    ("s10n05: 35.3 @ 1.86",           (1.856, 35.32), (2.55, 43.0),  "left",  BLUE,   True,  True),
    ("s10n06: 32.1 @ 2.03",           (2.029, 32.11), (2.82, 36.2),  "left",  BLUE,   True,  True),
    ("s12b14: 30.3 @ 2.18 (PCIe)!",   (2.182, 30.30), (3.00, 31.0),  "left",  RED,    True,  True),
    ("s13n08: 29.9 @ 2.50 (PCIe)",    (2.499, 29.93), (5.35, 29.5),  "left",  RED,    False, True),
    ("s8n02: 20.8 @ 3.04",            (3.037, 20.80), (1.26, 23.0),  "left",  BLUE,   True,  True),
    ("s10n08: 18.9 @ 3.33 (PCIe)!!",  (3.333, 18.86), (1.26, 18.2),  "left",  BLUE,   True,  True),
    ("s10n09: 17.6 @ 3.90",           (3.898, 17.55), (1.26, 15.0),  "left",  BLUE,   True,  True),
    ("s8n04: 16.8 @ 4.03",            (4.032, 16.81), (1.26, 12.6),  "left",  BLUE,   False, True),
    ("s9n02: 11.9 @ 4.62",            (4.624, 11.89), (6.30, 17.0),  "left",  PURPLE, True,  True),
    ("s11n07: 11.5 @ 4.70",           (4.702, 11.47), (6.55, 14.3),  "left",  PURPLE, True,  True),
    ("s10n10: 10.5 @ 4.92 (SXM4)!!",  (4.922, 10.53), (6.80, 12.1),  "left",  PURPLE, True,  True),
    ("s12b10: 9.76 @ 5.16 (PCIe)!!",  (5.155,  9.76), (4.55, 10.45), "right", RED,    True,  True),
    ("s10n20: 8.64 @ 5.29",           (5.294,  8.64), (4.55,  9.05), "right", PURPLE, True,  True),
    ("s12b12: 8.16 @ 5.74 (PCIe)!!",  (5.739,  8.16), (4.55,  7.98), "right", RED,    True,  True),
    ("s10n19: 7.65 @ 6.11",           (6.106,  7.65), (4.55,  7.05), "right", PURPLE, True,  True),
    ("s12b09: 7.44 @ 6.66 (40GB)!!",  (6.661,  7.44), (6.70,  6.64), "left",  RED,    True,  True),
    ("s10n01 (9.50 @ 5.94)",          (5.938,  9.50), (7.65, 10.20), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 7.20)",            (7.200,  9.07), (8.45,  8.95), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 7.75)",             (7.750,  8.23), (8.95,  8.00), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 8.65)",            (8.650,  7.53), (9.55,  7.22), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 11.78)",          (11.784, 8.70), (13.15, 9.85), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 12.31)",          (12.307, 8.44), (13.15, 7.65), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.60, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s8n01: 1.81 | s10n08: 3.33!\ns10n10: 4.92 SXM4 / 5.16 PCIe;\ns12b10 9.76 = 5.155 PCIe!!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -54), textcoords="offset points",
            fontsize=6.75, color=GREEN, fontweight="bold")

ax.set_xlim(1.20, 13.3)
ax.set_ylim(6.30, 60)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (SXM4-80GB ws12 + 40GB ws13 + PCIe-80GB ws14)", loc="left", fontsize=10.5, color=INK, fontweight="bold")
ax.set_xlabel("A100 ns / atom-step (SKUs labeled; PCIe 300W ~4.5% slower than SXM4 400-500W)", fontsize=8.3, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Verified B200 & A100 Pareto (331,776 atoms, < 34 bar!)
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(-2, 4), textcoords="offset points", fontsize=7.4, color=RED, ha="right", fontweight="bold")

# Previous V13 front vs new V14 front!
old_w = [(1.958, 34.40), (2.057, 34.38), (2.194, 33.26), (2.597, 31.90), (2.623, 31.30), (3.055, 30.36), (3.252, 29.62), (6.759, 29.17)]
stairs(ax, front(old_w), color=GRAY, lw=1.4, ls="--", zorder=2)
new_w = [(b2, vf) for _, vf, b2, _, kind, _ in WATER_MEAS if kind != "old"]
stairs(ax, front(new_w), color=BLUE, lw=2.4, zorder=3)

for lab, vf, b2, a1, kind, col in WATER_MEAS:
    mk = "*" if kind in ("2L_tc", "1L_nol0_w") else ("^" if kind == "1L_nol0" else ("D" if kind.startswith("1L") else "s"))
    sz = 175 if kind == "1L_nol0_w" else (105 if kind in ("2L_tc", "1L_nodir") else (76 if kind != "old" else 44))
    ax.scatter([b2], [vf], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.1, zorder=7 if kind == "1L_nol0_w" else 6)

ANN_W = [
    ("s11n23w (NO-L0 rc4.0):\n34.4 @ 1.89 (APCIe: 4.05)",             (1.893, 34.38), (1.02, 36.45), "left",  GREEN,  False),
    ("s12b06w NO-L0 rc4.2 (V14!!):\n33.26 @ 1.998 B200 / 4.29 A100!!",(1.998, 33.26), (3.12, 36.25), "left",  RED,    True),
    ("s11n21w NO-dir:\n31.9 @ 2.58 (A40: 5.93)",                      (2.577, 31.90), (1.02, 32.35), "left",  BLUE,   True),
    ("s11n20w NO-dir:\n31.3 @ 2.62 (A40: 6.00)",                      (2.623, 31.30), (1.02, 30.55), "left",  BLUE,   True),
    ("s12b16w DIET: 33.4 @ 2.80",                                     (2.797, 33.39), (3.95, 33.35), "left",  TEAL,   False),
    ("s10n15w: 30.4 @ 3.06\n(A80: 7.19)",                             (3.055, 30.36), (1.02, 28.65), "left",  BLUE,   True),
    ("s10n02w: 29.6 @ 3.25 ns!!\n(A40: 7.51)",                        (3.252, 29.62), (2.75, 27.85), "left",  BLUE,   True),
    ("s10n12w (2L): 31.5 @ 3.18",                                     (3.176, 31.51), (4.45, 31.50), "left",  PURPLE, False),
    ("prev ws13 front",                                               (2.194, 33.26), (4.35, 34.75), "left",  GRAY,   False),
    ("s6n15w: 29.2 @ 6.76\n(A100: 15.65)",                            (6.759, 29.17), (5.05, 28.10), "left",  ORANGE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.20, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.68))

ax.axvline(2.0, color=GREEN, lw=1.1, ls=":", zorder=1)
ax.set_xlim(0.96, 7.15)
ax.set_ylim(27.1, 37.8)
ax.set_title("Water — B200 & A100 (V14 s12b06w: 1.998 ns B200 / 4.29 A100!)", loc="left", fontsize=9.6, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (A40/A80 = SXM4, APCIe = 80GB PCIe)", fontsize=8.3, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: Verified B200 Kernel Anatomy (through ws14 champions!)
# =========================================================================
ax = ax_k
style(ax)
BARS = [
    ("s10n06 (32.1, V14)",      [0.009, 0.238, 0.531, 0.102, 0.205, 0.008], 1.019),
    ("s10n08 (18.9, V14)",      [0.159, 0.301, 0.455, 0.102, 0.275, 0.307], 1.519),
    ("s12b10 (9.76, V14!)",     [0.129, 0.640, 0.519, 0.301, 0.480, 0.262], 2.243),
    ("s12b12 (8.16, V14!)",     [0.155, 0.673, 0.576, 0.301, 0.531, 0.307], 2.460),
    ("s12b09 (7.44, V14!)",     [0.238, 0.742, 0.615, 0.301, 0.627, 0.442], 2.878),
    ("s12b06w NO-L0 (33.3!!)",  [0.008, 0.519, 0.662, 0.335, 0.525, 0.008], 1.998),
    ("s11n21w NO-dir (31.9)",   [0.246, 0.500, 0.612, 0.341, 0.525, 0.420], 2.577),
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
    ax.text(left + 0.06, yi, f"{tot_m:.3f} ns", va="center", ha="left", fontsize=7.2, color=INK, fontweight="bold")
ax.set_yticks(ys)
ax.set_yticklabels([b[0] for b in BARS], fontsize=7.2, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 3.85)
ax.set_xlabel("B200 ns / atom-step (measured total, round ws14)", fontsize=8.4, color=INK2)
ax.set_title("LOUPT_WS V14b B200 kernel anatomy (new champions)", loc="left", fontsize=10.0, color=INK, fontweight="bold")
ax.legend([Rectangle((0, 0), 1, 1, facecolor=c) for c in SEG_COLS], SEG_LABS,
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=7.0, ncol=2, handlelength=1.1)

handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="LOUPT_WS: 2L B2-V (SIMT)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=PURPLE, markersize=11, label="LOUPT_WS: 2L L=2 C=16 (TC)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=RED, markersize=12, label="New ws14 V14b winners (s12b06w / s12b09..14)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markersize=7.5, label="LOUPT_WS: 1L Sp=S C0=1 (TC)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markersize=7.5, label="LOUPT_WS: 1L C0=4+dir (TC)"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=GREEN, markersize=7.5, label="NO-L0 Water / V16 1L"),
    Line2D([0], [0], color=GRAY, lw=1.4, ls="--", label="Previous ws13 front"),
]
fig.suptitle("Loup-T Verified Pareto Frontier — LOUPT_WS V14b through Round ws14 (4 Dec 2026, 100% Actual Measured B200 & A100)",
             y=0.985, fontsize=12.1, fontweight="bold", color=INK)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4,
           frameon=False, fontsize=8.0, columnspacing=1.2, handletextpad=0.5)

out = os.path.join(HERE, "pareto_3dec_l.png")
fig.subplots_adjust(top=0.845, bottom=0.08, left=0.045, right=0.985)
fig.savefig(out, dpi=180, facecolor=SURF)
print("wrote", out)
