"""Loup-T Verified Pareto Frontier, 4 Dec 2026 (post Modal round ws13 — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, best measured LOUPT_WS V12c/V13 vs V11b & afternoon baselines).
  * NEW ALL-TIME RECORD: s12b09_r2 = 7.44 / 5.21 meV/A @ 2.904 ns B200 (1.43x faster & more accurate than 2L40 koa 7.53 @ 4.15 ns!).
  * L=1 B200 wins in V13: s8n02 1.390 ns, s10n08 (<20 champ) 18.86 @ 1.529 ns, s10n09 1.833 ns, s8n04 1.887 ns.
- Panel 2: SrTiO3 on A100 (320K atoms, 2 passes: A100-SXM4-80GB ws12 + A100-SXM4-40GB ws13 clearly marked).
  * s12b09_r2 = 7.44 @ 6.661 ns EVEN on slower A100-40GB; s10n10 = 10.53 @ 4.922 ns A100-80GB (<= 5.0 ns!).
- Panel 3 (Top): Water Verified B200 & A100 Pareto (< 34 meV/A bar; 331,776 atoms, <= 0.07% drift).
  * MASSIVE BREAKTHROUGH: s12b06w (NO-L0 rc4.2, HFMA2=1) = 33.26 @ 2.194 ns B200 / 4.727 ns A100-40GB (FIRST < 5.0 ns A100 Water under 34 meV/A!).
  * s11n21w (NO-dir rc3.2) = 31.90 @ 2.597 ns B200 / 5.927 ns A100-40GB (FIRST < 32 meV/A Water < 2.60 B200 & < 6.0 A100!).
  * s11n20w (NO-dir rc3.3) = 31.30 @ 2.623 ns B200 / 5.995 ns A100-40GB (HFMA2=1)!
- Panel 3 (Bottom): Verified B200 kernel anatomy across current champions (highlighting NO-L0 s12b06w with zero k0/k0b!).

Run: uv run --with matplotlib python pareto_3dec_k.py (writes pareto_3dec_k.png beside this file).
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

# Previous V12c measured frontier (round ws12, B200 & A100-SXM4-80GB)
PREV_WS12_B200 = [
    (0.923, 35.71), (0.945, 35.32), (1.020, 32.11), (1.309, 28.19),
    (1.410, 20.80), (1.549, 18.86), (1.882, 17.55), (1.927, 16.81),
    (2.048, 11.89), (2.123, 11.47), (2.172, 10.97), (2.201, 10.53),
    (2.361, 8.64),  (2.585, 8.18),  (2.675, 7.65),  (4.150, 7.53),
]
PREV_WS12_A100 = [
    (1.805, 35.71), (1.856, 35.32), (2.029, 32.11), (2.653, 28.19),
    (3.037, 20.80), (3.374, 18.86), (3.898, 17.55), (4.032, 16.81),
    (4.624, 11.89), (4.702, 11.47), (4.869, 10.97), (4.922, 10.53),
    (5.294, 8.64),  (5.901, 8.18),  (6.106, 7.65),  (8.650, 7.53),
]

# 100% ACTUAL MEASURED SrTiO3 B200 & A100 timings (best verified from Modal rounds ws12 V12c & ws13 V13)
# Note: ws12 A100 ran on A100-SXM4-80GB; ws13 A100 ran on A100-SXM4-40GB (s12b09_r2 real ckpt).
# (label, valid_F, b200_ns, a100_ns, kind)
STO_MEAS = [
    # LOUPT_WS 2L B2-V (SIMT)
    ("s8n01_r2 (2L l1 nol0 H2=8)",              35.71, 0.923,  1.805, "ws_2L"),
    ("s10n05_r2 (2L l1 nol0 H2=16)",            35.32, 0.945,  1.856, "ws_2L"),
    ("s10n06_r2 (2L l1 nol0 3.6/3.4)",          32.11, 1.020,  2.029, "ws_2L"),
    ("s11n02_r2 (2L l1 nol0 + t55)",            28.19, 1.307,  2.653, "ws_2L"),
    ("s8n02_r2 (2L l1 r0=4.5, V13)",            20.80, 1.390,  3.037, "ws_2L"),
    ("s10n08_r2 (2L l1+dir r0=4.5, V13)",       18.86, 1.529,  3.374, "ws_2L"),
    ("s10n09_r2 (2L l1 C=16 r0=4.5, V13)",      17.55, 1.833,  3.898, "ws_2L"),
    ("s8n04_r2 (2L l1 C=16 r0=5.5, V13)",       16.81, 1.887,  4.032, "ws_2L"),
    # LOUPT_WS 2L L=2 C=16 (TC)
    ("s9n02_r2 (2L l2 C=16 r0=4.5)",            11.89, 2.048,  4.624, "ws_2L_tc"),
    ("s11n07_r2 (2L l2 3.3/3.2 r0=4.0)",        11.47, 2.123,  4.702, "ws_2L_tc"),
    ("s9n19_r2 (2L l2 C=16+dir r0=4.5)",        10.97, 2.172,  4.869, "ws_2L_tc"),
    ("s10n10_r2 (2L l2 3.3/3.2 r0=4.5 H2=16)",  10.53, 2.201,  4.922, "ws_2L_tc"),
    ("s10n03_r2 (2L l2 3.3/3.2 r0=5.5 H2=16)",   9.80, 2.430,  5.539, "ws_2L_tc"),
    ("s10n20_r2 (2L l2 3.6/3.4 r0=4.5 H2=16)",   8.64, 2.361,  5.294, "ws_2L_tc"),
    ("s10n11_r2 (2L l2 3.6/3.4 r0=5.5 H2=16)",   8.18, 2.585,  5.901, "ws_2L_tc"),
    ("s10n19_r2 (2L l2 3.8/3.6 r0=5.5 H2=16)",   7.65, 2.675,  6.106, "ws_2L_tc"),
    ("s12b09_r2 (2L l2 4.0/3.8 r0=5.5, V13!)",   7.44, 2.904,  6.661, "ws_2L_rec"),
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

# 100% ACTUAL MEASURED Water B200 & A100 timings (best verified from Modal ws12 & ws13, 331,776 atoms)
# Note: ws13 A100 ran on A100-SXM4-40GB (even slower HBM than ws12 80GB, yet beat 5.0 ns & 6.0 ns!)
WATER_MEAS = [
    # (label, valid_F, b200_ns, a100_ns, kind, color)
    ("s11n22w (1L NO-L0 rc3.8)",                34.40, 1.958,  4.176, "1L_nol0",  GREEN),
    ("s11n23w (1L NO-L0 rc4.0)",                34.38, 2.057,  4.389, "1L_nol0",  GREEN),
    ("s12b06w (1L NO-L0 rc4.2, HFMA2=1!)",      33.26, 2.194,  4.727, "1L_nol0_w",RED),
    ("s12b06w (1L NO-L0 rc4.2, FP32 l1b)",      33.26, 2.262,  4.835, "1L_nol0",  GREEN),
    ("s11n21w (1L rc3.2 NO-dir, V13!)",         31.90, 2.597,  5.927, "1L_nodir", BLUE),
    ("s11n20w (1L rc3.3 NO-dir, V12/V13h1)",    31.30, 2.623,  5.995, "1L_nodir", BLUE),
    ("s11n10w (1L rc3.6 q1)",                   32.92, 2.751,  6.488, "1L_q1",    TEAL),
    ("s10n13w (1L rc3.3+dir l0=6)",             31.84, 2.783,  6.444, "1L_c1",    BLUE),
    ("s11n09w (1L rc3.6 rc2=5.0 r0=5.0)",       32.49, 2.793,  6.492, "1L_c1",    TEAL),
    ("s12b16w (1L rc3.6 NO-dir DIET TC)",       33.39, 2.815,  6.421, "1L_c1",    TEAL),
    ("s10n14w (1L rc3.4+dir)",                  31.36, 2.884,  6.824, "1L_c1",    BLUE),
    ("s10n15w (1L rc3.6+dir)",                  30.36, 3.055,  7.191, "1L_c1",    BLUE),
    ("s10n12w (2L 3.6/3.4+dir H2=16)",          31.51, 3.176,  7.238, "2L_tc",    PURPLE),
    ("s10n02w (1L rc3.8+dir)",                  29.62, 3.252,  7.512, "1L_c1",    BLUE),
    ("s6n15w (1L C0=4+dir, ws8)",               29.17, 6.759, 15.651, "1L_c4",    ORANGE),
    ("s6n16w (prev ws5b C0=4+dir)",             33.97, 5.550, 14.225, "old",      GRAY),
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


fig = plt.figure(figsize=(22.8, 9.4), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.30, 1.18, 1.06], height_ratios=[1.05, 1.05], hspace=0.40, wspace=0.22)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 (100% ACTUAL MEASURED, THROUGH ROUND ws13)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.42, 6.4), 0.58, MUST - 6.4, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

stairs(ax, front([(c, e) for _, e, c in PREV_B200]), color=GRAY, lw=1.2, ls=":", zorder=1)
stairs(ax, front(PREV_WS12_B200), color=GRAY, lw=1.4, ls="--", zorder=2)
ax.annotate("prev V12c front\n(round ws12)", (2.675, 7.65), xytext=(3.60, 14.5), textcoords="data",
            fontsize=7.2, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=0.18"))

meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([b2], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws_2L_rec":
        ax.scatter([b2], [vf], s=175, marker="*", color=RED, edgecolor=SURF, lw=0.9, zorder=8)
    elif kind == "ws_2L_tc":
        ax.scatter([b2], [vf], s=122, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws_1L_c1":
        ax.scatter([b2], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws_1L_c4":
        ax.scatter([b2], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([b2], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ax.text(2.42, 86.0,
        "Verified breakthroughs through round ws13:\n"
        "• s12b09 (NEW RECORD!): 7.44 / 5.21 @ 2.904 ns B200\n"
        "  (beats 2L40 7.53 @ 4.15 ns on BOTH acc & 1.43x speed!)\n"
        "• s10n08 (<20 champ): 18.86 @ 1.529 ns B200 (-0.020)\n"
        "• s8n02: 20.80 @ 1.390 ns | s10n09: 17.55 @ 1.833 ns\n"
        "• Sub-1 ns: s8n01 35.7 @ 0.923 | s10n05 35.3 @ 0.945\n"
        "• Trained, queued for ws14: s12b10 (9.76), s12b11 (9.21),\n"
        "  s12b12 (8.16) — poised for <=5 ns A100 sub-10 meV/A!",
        fontsize=6.45, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5", edgecolor=RED, lw=0.9, alpha=0.95), zorder=8)

ANN_B200 = [
    ("s8n01: 35.7 @ 0.923 ns!", (0.923, 35.71), (1.14, 68.0),  "left",  BLUE,   True,  True),
    ("s10n05: 35.3 @ 0.945!!",  (0.945, 35.32), (1.42, 50.5),  "left",  BLUE,   True,  True),
    ("s10n06: 32.1 @ 1.02 ns!", (1.020, 32.11), (1.42, 36.5),  "left",  BLUE,   True,  True),
    ("s11n02: 28.2 @ 1.31!",    (1.307, 28.19), (1.60, 29.0),  "left",  BLUE,   False, True),
    ("s8n02: 20.8 @ 1.39 ns!",  (1.390, 20.80), (0.46, 23.8),  "left",  BLUE,   True,  True),
    ("s10n08: 18.9 @ 1.53 ns!!",(1.529, 18.86), (0.46, 18.2),  "left",  BLUE,   True,  True),
    ("s10n09: 17.6 @ 1.83!",    (1.833, 17.55), (0.46, 14.3),  "left",  BLUE,   False, True),
    ("s9n02: 11.9 @ 2.05",      (2.048, 11.89), (2.56, 14.6),  "left",  PURPLE, True,  True),
    ("s11n07: 11.5 @ 2.12!",    (2.123, 11.47), (2.78, 12.6),  "left",  PURPLE, True,  True),
    ("s10n10: 10.5 @ 2.20 ns!", (2.201, 10.53), (2.92, 10.9),  "left",  PURPLE, True,  True),
    ("s10n20: 8.64 @ 2.36 ns!", (2.361,  8.64), (1.72,  9.70), "right", PURPLE, True,  True),
    ("s10n11: 8.18 @ 2.59 ns!", (2.585,  8.18), (1.72,  8.35), "right", PURPLE, True,  True),
    ("s10n19: 7.65 @ 2.68 ns!", (2.675,  7.65), (1.72,  7.25), "right", PURPLE, True,  True),
    ("s12b09: 7.44 @ 2.90 ns!!",(2.904,  7.44), (3.08,  6.72), "left",  RED,    True,  True),
    ("s10n01 (9.50 @ 2.46)",    (2.458,  9.50), (3.12,  9.70), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 3.45)",      (3.450,  9.07), (3.65,  8.85), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 3.71)",       (3.710,  8.23), (3.92,  7.95), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 4.15)",      (4.150,  7.53), (4.30,  7.25), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 4.48)",     (4.480,  8.70), (5.28, 10.45), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 4.85)",     (4.845,  8.44), (5.28,  7.90), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.75, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.923 & 0.945 ns!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.5, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 5.32)
ax.set_ylim(6.35, 90)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60, 80])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (LOUPT_WS V12c/V13, 100% measured)", loc="left", fontsize=11.3, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, 2 passes, <= 0.10% typical drift)", fontsize=8.8, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (100% ACTUAL MEASURED, ws12 80GB + ws13 40GB)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.35), 4.0, MUST - 6.35, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front(PREV_WS12_A100), color=GRAY, lw=1.4, ls="--", zorder=2)
meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.5, zorder=3)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([a1], [vf], s=84, color=BLUE, edgecolor=SURF, lw=1.5, zorder=6)
    elif kind == "ws_2L_rec":
        ax.scatter([a1], [vf], s=175, marker="*", color=RED, edgecolor=SURF, lw=0.9, zorder=8)
    elif kind == "ws_2L_tc":
        ax.scatter([a1], [vf], s=122, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws_1L_c1":
        ax.scatter([a1], [vf], s=74, marker="D", color=TEAL, edgecolor=SURF, lw=1.3, zorder=6)
    elif kind == "ws_1L_c4":
        ax.scatter([a1], [vf], s=68, marker="D", color=ORANGE, edgecolor=SURF, lw=1.3, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=64, marker="^", color=GREEN, edgecolor=SURF, lw=1.3, zorder=5)
    else:
        ax.scatter([a1], [vf], s=52, color=INK2, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

ANN_A100 = [
    ("s8n01: 35.7 @ 1.81 ns!",        (1.805, 35.71), (2.22, 49.0),  "left",  BLUE,   True,  True),
    ("s10n05: 35.3 @ 1.86!",          (1.856, 35.32), (2.55, 41.5),  "left",  BLUE,   True,  True),
    ("s10n06: 32.1 @ 2.03 ns!",       (2.029, 32.11), (2.75, 34.5),  "left",  BLUE,   True,  True),
    ("s11n02: 28.2 @ 2.65",           (2.653, 28.19), (5.20, 29.0),  "left",  BLUE,   False, True),
    ("s8n02: 20.8 @ 3.04",            (3.037, 20.80), (1.26, 23.0),  "left",  BLUE,   True,  True),
    ("s10n08: 18.9 @ 3.37 ns!",       (3.374, 18.86), (1.28, 18.2),  "left",  BLUE,   True,  True),
    ("s10n09: 17.6 @ 3.90 ns!",       (3.898, 17.55), (1.28, 15.0),  "left",  BLUE,   True,  True),
    ("s8n04: 16.8 @ 4.03 ns",         (4.032, 16.81), (1.28, 12.6),  "left",  BLUE,   False, True),
    ("s9n02: 11.9 @ 4.62",            (4.624, 11.89), (6.05, 16.5),  "left",  PURPLE, True,  True),
    ("s11n07: 11.5 @ 4.70 ns!",       (4.702, 11.47), (6.30, 14.0),  "left",  PURPLE, True,  True),
    ("s10n10: 10.5 @ 4.92 ns!!",      (4.922, 10.53), (6.60, 11.8),  "left",  PURPLE, True,  True),
    ("s10n20: 8.64 @ 5.29 ns!",       (5.294,  8.64), (4.45,  9.35), "right", PURPLE, True,  True),
    ("s10n11: 8.18 @ 5.90 ns!",       (5.901,  8.18), (4.45,  8.20), "right", PURPLE, True,  True),
    ("s10n19: 7.65 @ 6.11 ns!",       (6.106,  7.65), (4.45,  7.20), "right", PURPLE, True,  True),
    ("s12b09: 7.44 @ 6.66 (40GB)!!",  (6.661,  7.44), (6.50,  6.66), "left",  RED,    True,  True),
    ("s10n01 (9.50 @ 5.94)",          (5.938,  9.50), (7.60, 10.10), "left",  TEAL,   False, True),
    ("2L36 (9.07 @ 7.20)",            (7.200,  9.07), (8.45,  8.95), "left",  INK2,   False, True),
    ("kt6 (8.23 @ 7.75)",             (7.750,  8.23), (8.95,  8.00), "left",  INK2,   False, True),
    ("2L40 (7.53 @ 8.65)",            (8.650,  7.53), (9.55,  7.22), "left",  INK2,   False, True),
    ("s8n08 (8.70 @ 11.78)",          (11.784, 8.70), (13.15, 9.85), "right", ORANGE, False, True),
    ("s8n24 (8.44 @ 12.31)",          (12.307, 8.44), (13.15, 7.65), "right", ORANGE, False, True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.72, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.75, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s8n01: 1.81 ns!\ns10n06: 2.03 ns!\ns10n08: 3.37 ns!\ns11n07: 4.70 ns!\ns10n10: 4.92 ns!!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -68), textcoords="offset points",
            fontsize=6.85, color=GREEN, fontweight="bold")

ax.set_xlim(1.20, 13.3)
ax.set_ylim(6.35, 60)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (LOUPT_WS V12c 80GB + V13 40GB)", loc="left", fontsize=11.3, color=INK, fontweight="bold")
ax.set_xlabel("A100-SXM4 ns / atom-step (80GB ws12; s12b09 on 40GB ws13)", fontsize=8.7, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Verified B200 & A100 Pareto (331,776 atoms, < 34 bar!)
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(-2, 4), textcoords="offset points", fontsize=7.4, color=RED, ha="right", fontweight="bold")

# Previous V12c front vs new V13 front!
old_w = [(1.958, 34.40), (2.057, 34.38), (2.623, 31.30), (3.055, 30.36), (3.252, 29.62), (6.759, 29.17)]
stairs(ax, front(old_w), color=GRAY, lw=1.4, ls="--", zorder=2)
new_w = [(b2, vf) for _, vf, b2, _, kind, _ in WATER_MEAS if kind != "old"]
stairs(ax, front(new_w), color=BLUE, lw=2.4, zorder=3)

for lab, vf, b2, a1, kind, col in WATER_MEAS:
    mk = "*" if kind in ("2L_tc", "1L_nol0_w") else ("^" if kind == "1L_nol0" else ("D" if kind.startswith("1L") else "s"))
    sz = 165 if kind == "1L_nol0_w" else (105 if kind in ("2L_tc", "1L_nodir") else (76 if kind != "old" else 44))
    ax.scatter([b2], [vf], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.1, zorder=7 if kind == "1L_nol0_w" else 6)

ANN_W = [
    ("s11n22w (NO-L0): 34.4 @ 1.96\n(A80: 4.18)",                 (1.958, 34.40), (1.05, 36.45), "left",  GREEN,  False),
    ("s12b06w NO-L0 rc4.2 (HFMA2=1):\n33.26 @ 2.19 B200 / 4.73 A40!!", (2.194, 33.26), (3.15, 36.25), "left",  RED,    True),
    ("s11n21w NO-dir:\n31.9 @ 2.60 (A40: 5.93)",                  (2.597, 31.90), (1.05, 32.30), "left",  BLUE,   True),
    ("s11n20w NO-dir:\n31.3 @ 2.62 (A40: 6.00)",                  (2.623, 31.30), (1.05, 30.55), "left",  BLUE,   True),
    ("s12b16w DIET: 33.4 @ 2.82",                                 (2.815, 33.39), (3.85, 33.35), "left",  TEAL,   False),
    ("s10n15w: 30.4 @ 3.06\n(A80: 7.19)",                         (3.055, 30.36), (1.05, 28.65), "left",  BLUE,   True),
    ("s10n02w: 29.6 @ 3.25 ns!!\n(A40: 7.51)",                    (3.252, 29.62), (2.75, 27.85), "left",  BLUE,   True),
    ("s10n12w (2L): 31.5 @ 3.18",                                 (3.176, 31.51), (4.45, 31.50), "left",  PURPLE, False),
    ("prev ws12 front",                                           (2.623, 34.38), (4.35, 34.75), "left",  GRAY,   False),
    ("s6n15w: 29.2 @ 6.76\n(A100: 15.65)",                        (6.759, 29.17), (5.05, 28.10), "left",  ORANGE, True),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.25, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.68))

ax.set_xlim(0.98, 7.15)
ax.set_ylim(27.1, 37.8)
ax.set_title("Water — B200 & A100 (s12b06w: FIRST <5 ns A100 under 34!)", loc="left", fontsize=9.8, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (A40 = A100-40GB, A80 = A100-80GB)", fontsize=8.4, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: Verified B200 Kernel Anatomy (through ws13 champions!)
# =========================================================================
ax = ax_k
style(ax)
BARS = [
    ("s10n06 (32.1, ws12)",     [0.009, 0.236, 0.535, 0.106, 0.202, 0.009], 1.020),
    ("s10n08 (18.9, ws13)",     [0.158, 0.304, 0.461, 0.112, 0.275, 0.304], 1.529),
    ("s10n10 (10.5, ws12)",     [0.156, 0.579, 0.496, 0.298, 0.445, 0.317], 2.201),
    ("s12b09 (7.44, ws13!)",    [0.239, 0.752, 0.618, 0.317, 0.624, 0.442], 2.904),
    ("s12b06w NO-L0 (33.3!)",   [0.009, 0.700, 0.673, 0.340, 0.528, 0.009], 2.194),
    ("s11n21w NO-dir (31.9)",   [0.249, 0.503, 0.629, 0.345, 0.528, 0.423], 2.597),
    ("s10n02w (29.6, ws12)",    [0.281, 0.731, 0.623, 0.269, 0.910, 0.522], 3.252),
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
    ax.text(left + 0.07, yi, f"{tot_m:.2f} ns", va="center", ha="left", fontsize=7.4, color=INK, fontweight="bold")
ax.set_yticks(ys)
ax.set_yticklabels([b[0] for b in BARS], fontsize=7.2, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 4.45)
ax.set_xlabel("B200 ns / atom-step (measured total, rounds ws12/ws13)", fontsize=8.4, color=INK2)
ax.set_title("LOUPT_WS B200 kernel anatomy (new champions)", loc="left", fontsize=10.1, color=INK, fontweight="bold")
ax.legend([Rectangle((0, 0), 1, 1, facecolor=c) for c in SEG_COLS], SEG_LABS,
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=7.0, ncol=2, handlelength=1.1)

handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="LOUPT_WS: 2L B2-V (SIMT)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=PURPLE, markersize=11, label="LOUPT_WS: 2L L=2 C=16 (TC)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=RED, markersize=12, label="New ws13 headline winners (s12b09 / s12b06w)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markersize=7.5, label="LOUPT_WS: 1L Sp=S C0=1 (TC)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markersize=7.5, label="LOUPT_WS: 1L C0=4+dir (TC)"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=GREEN, markersize=7.5, label="NO-L0 Water / V16 1L"),
    Line2D([0], [0], color=GRAY, lw=1.4, ls="--", label="Previous ws12 front"),
]
fig.suptitle("Loup-T Verified Pareto Frontier — LOUPT_WS through Round ws13 (4 Dec 2026, 100% Actual Measured B200 & A100)",
             y=0.985, fontsize=12.3, fontweight="bold", color=INK)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4,
           frameon=False, fontsize=8.1, columnspacing=1.2, handletextpad=0.5)

out = os.path.join(HERE, "pareto_3dec_k.png")
fig.subplots_adjust(top=0.845, bottom=0.08, left=0.045, right=0.985)
fig.savefig(out, dpi=180, facecolor=SURF)
print("wrote", out)
