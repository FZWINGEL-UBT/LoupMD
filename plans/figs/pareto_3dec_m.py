"""Loup-T Verified Pareto Frontier, 4 Dec 2026 (post Modal round ws15 — 100% ACTUAL MEASURED B200 & A100 timings):
- Panel 1: SrTiO3 on B200 (320K atoms, 2 opposite-order passes, <= 0.12% drift; LOUPT_WS V15 vs V14b & afternoon baselines).
  * s14n13_r2 (NEW V15 FASTEST IN-BAR!): 37.43 / 29.44 @ 0.920 ns B200 (beats s8n01 0.923 & s10n05 0.937 via A3 TL_ONLY+Cv=1!).
  * s14n12_r2 (NEW V15 PARETO!): 10.44 / 7.39 @ 2.140 ns B200 (-0.061 ns & -0.09 meV/A vs s10n10 10.53 @ 2.201!).
  * s14n11_r2 (NEW V15 PARETO!): 10.23 / 7.22 @ 2.167 ns B200 (-0.057 ns vs s12b10 2.224; a3f+a3b = 0.467 vs 0.525!).
  * s15n14_r2 (L=1 + l0-quad): 14.40 / 10.60 @ 2.137 ns B200 / 4.922 ns A100-40GB (k0b quad = 0.694 ns -> V16 target!).
  * s15n16_r2 (L=2 + l0-quad): 9.38 / 6.57 @ 2.685 ns B200 (k0b quad = 0.624 ns; s15n17 l0-vec1 8.42 skips quad k0b!).
  * s15n27/21/26/11_r2 (NO-L0 B2-R v1): 27.61@1.76, 18.03@2.59, 13.47@2.52, 11.05@3.21 (b2r_fwd = 0.94-1.22 ns -> V16 split target!).
- Panel 2: SrTiO3 on A100 (320K atoms, 2 passes, <= 0.31% drift; SKUs explicitly labeled: SXM4-80GB ws12, SXM4-40GB ws13/ws15, PCIe-80GB ws14).
  * s14n13_r2 = 37.43 @ 1.997 ns A100-40GB | s14n12_r2 = 10.44 @ 5.006 ns A100-40GB (-0.184 ns vs s12b10 5.190 on SAME GPU!).
  * s15n14_r2 = 14.40 @ 4.922 ns A100-40GB (under 5.0 ns A100-40GB with L=1!).
- Panel 3 (Top): Water Verified B200 & A100 Pareto (< 34 meV/A bar; 331,776 atoms, <= 0.12% drift).
  * s12b06w (NO-L0 rc4.2 B2-P) = 33.26 @ 1.998 ns B200 / 4.287 ns A100-PCIe (4.303 A100-40GB).
  * s15n25w (NEW NO-L0 rc3.3 B2-R v1) = 31.48 @ 2.697 ns B200 (dg2; 2.582 dg1) / 6.108 ns A100-40GB (L1 ONLY 0.977 ns B200!).
  * s15n02w (NO-L0 rc3.6 B2-R v1) = 31.87 @ 2.835 ns | s15n01w (NO-L0 rc4.2 B2-R v1) = 31.16 @ 3.127 ns B200.
  * s11n20w (NO-dir rc3.3 B2-P) = 31.30 @ 2.623 ns | s10n02w (<30 champ) = 29.62 @ 3.252 ns B200.
- Panel 3 (Bottom): Verified B200 kernel anatomy showing V15 A3 TL_ONLY wins & exact V16 b2r_fwd / k0b_quad targets!

Run: uv run --with matplotlib python pareto_3dec_m.py (writes pareto_3dec_m.png beside this file).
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

# Previous V14b measured frontier (through round ws14)
PREV_WS14_B200 = [
    (0.923, 35.71), (0.943, 35.32), (1.019, 32.11), (1.048, 30.30), (1.188, 29.93),
    (1.307, 28.19), (1.378, 20.80), (1.519, 18.86), (1.833, 17.55), (1.887, 16.81),
    (2.048, 11.89), (2.123, 11.47), (2.201, 10.53), (2.243, 9.76),  (2.288, 9.21),
    (2.361, 8.64),  (2.460, 8.16),  (2.675, 7.65),  (2.878, 7.44),
]
PREV_WS14_A100 = [
    (1.805, 35.71), (1.856, 35.32), (2.029, 32.11), (2.182, 30.30), (2.499, 29.93),
    (2.653, 28.19), (3.037, 20.80), (3.333, 18.86), (3.898, 17.55), (4.032, 16.81),
    (4.624, 11.89), (4.702, 11.47), (4.922, 10.53), (5.155, 9.76),  (5.294, 8.64),
    (5.739, 8.16),  (6.106, 7.65),  (6.661, 7.44),
]

# 100% ACTUAL MEASURED SrTiO3 B200 & A100 timings (best verified across ws12 SXM4-80GB, ws13/ws15 SXM4-40GB, ws14 PCIe-80GB)
# (label, valid_F, b200_ns, a100_ns, kind)
STO_MEAS = [
    # LOUPT_WS 2L B2-V (SIMT L=1)
    ("s14n13_r2 (2L l1 nol0 Cv1 TL, V15!)",     37.43, 0.920,  1.997, "ws_v15_win"),
    ("s8n01_r2 (2L l1 nol0 H2=8)",              35.71, 0.923,  1.805, "ws_2L"),
    ("s10n05_r2 (2L l1 nol0 H2=16, V15)",       35.32, 0.937,  1.856, "ws_2L"),
    ("s14n09_r2 (2L l1 nol0 3.6/3.4 TL, V15)",  36.00, 0.946,  2.070, "ws_v15_alt"),
    ("s10n06_r2 (2L l1 nol0 3.6/3.4, V14)",     32.11, 1.019,  2.029, "ws_2L"),
    ("s12b14_r2 (2L l1 nol0 3.8/3.4, V14)",     30.30, 1.048,  2.182, "ws_2L"),
    ("s13n08_r2 (2L l1 nol0+t42, V14)",         29.93, 1.188,  2.499, "ws_2L"),
    ("s11n02_r2 (2L l1 nol0+t55)",              28.19, 1.307,  2.653, "ws_2L"),
    ("s8n02_r2 (2L l1 r0=4.5, V14)",            20.80, 1.378,  3.037, "ws_2L"),
    ("s10n08_r2 (2L l1+dir r0=4.5, V14)",       18.86, 1.519,  3.333, "ws_2L"),
    ("s14n10_r2 (2L l1+dir 3.6/3.4 TL, V15)",   18.69, 1.612,  3.582, "ws_v15_alt"),
    ("s10n09_r2 (2L l1 C=16 r0=4.5, V13)",      17.55, 1.833,  3.898, "ws_2L"),
    ("s8n04_r2 (2L l1 C=16 r0=5.5, V13)",       16.81, 1.887,  4.032, "ws_2L"),
    # New V15 architectures: --l0-quad 1 & B2-R v1
    ("s15n27_r2 (NO-L0 l1 B2-R rc2=4.5, V15)",  27.61, 1.757,  3.830, "ws_b2r"),
    ("s15n14_r2 (2L l1+dir+quad TL, V15)",      14.40, 2.137,  4.922, "ws_quad"),
    ("s15n21_r2 (NO-L0 l1 B2-R q4d2, V15)",     18.03, 2.592,  5.586, "ws_b2r"),
    ("s15n26_r2 (NO-L0 l2 B2-R q2d1, V15)",     13.47, 2.520,  5.811, "ws_b2r"),
    ("s15n11_r2 (NO-L0 l2 B2-R q4d2, V15)",     11.05, 3.208,  7.176, "ws_b2r"),
    ("s15n16_r2 (2L l2+dir+quad TL, V15)",       9.38, 2.685,  6.211, "ws_quad"),
    # LOUPT_WS 2L L=2 C=16 (TC)
    ("s9n02_r2 (2L l2 C=16 r0=4.5)",            11.89, 2.048,  4.624, "ws_2L_tc"),
    ("s11n07_r2 (2L l2 3.3/3.2 r0=4.0)",        11.47, 2.123,  4.702, "ws_2L_tc"),
    ("s14n12_r2 (2L l2 3.5/3.3 Cv1 TL, V15!)",  10.44, 2.140,  5.006, "ws_v15_rec"),
    ("s14n11_r2 (2L l2 3.5/3.3 Cv2 TL, V15!)",  10.23, 2.167,  5.061, "ws_v15_rec"),
    ("s10n10_r2 (2L l2 3.3/3.2 r0=4.5)",        10.53, 2.201,  4.922, "ws_2L_tc"),
    ("s12b10_r2 (2L l2 3.5/3.3 r0=4.0, V15)",    9.76, 2.224,  5.155, "ws_2L_tc"),
    ("s12b11_r2 (2L l2 3.6/3.4 r0=4.0, V14)",    9.21, 2.288,  5.347, "ws_2L_tc"),
    ("s10n20_r2 (2L l2 3.6/3.4 r0=4.5)",         8.64, 2.361,  5.294, "ws_2L_tc"),
    ("s12b12_r2 (2L l2 3.8/3.6 r0=4.5, V14)",    8.16, 2.460,  5.739, "ws_2L_tc"),
    ("s10n19_r2 (2L l2 3.8/3.6 r0=5.5)",         7.65, 2.675,  6.106, "ws_2L_tc"),
    ("s12b09_r2 (2L l2 4.0/3.8 r0=5.5, V14)",    7.44, 2.878,  6.661, "ws_2L_tc"),
    # LOUPT_WS 1L + B2-P & Older anchors
    ("s10n01_r2 (1L l2+dir l0=6 nb2=8)",         9.50, 2.458,  5.938, "ws_1L_c1"),
    ("s3n01 (1L l2 r0=5.5, V16)",               15.46, 1.956,  4.813, "v16_1L"),
    ("2L36 (kob)",                               9.07, 3.450,  7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                             8.23, 3.710,  7.750, "anchor_2L"),
    ("2L40 (koa)",                               7.53, 4.150,  8.650, "anchor_2L"),
]

# 100% ACTUAL MEASURED Water B200 & A100 timings
WATER_MEAS = [
    # (label, valid_F, b200_ns, a100_ns, kind, color)
    ("s11n23w (1L NO-L0 rc4.0 B2-P)",            34.38, 1.893,  4.051, "1L_nol0",   GREEN),
    ("s12b06w (1L NO-L0 rc4.2 B2-P, V14!)",      33.26, 1.998,  4.287, "1L_nol0_w", RED),
    ("s11n21w (1L rc3.2 NO-dir B2-P)",           31.90, 2.577,  5.927, "1L_nodir",  BLUE),
    ("s11n20w (1L rc3.3 NO-dir B2-P)",           31.30, 2.623,  5.995, "1L_nodir",  BLUE),
    ("s15n25w (NO-L0 rc3.3 B2-R v1, V15!)",      31.48, 2.697,  6.108, "b2r_new",   ORANGE),
    ("s15n02w (NO-L0 rc3.6 B2-R v1, V15)",       31.87, 2.835,  6.366, "b2r_new",   ORANGE),
    ("s15n01w (NO-L0 rc4.2 B2-R v1, V15)",       31.16, 3.127,  6.944, "b2r_new",   ORANGE),
    ("s10n15w (1L rc3.6+dir B2-P)",              30.36, 3.055,  7.191, "1L_c1",     BLUE),
    ("s10n02w (1L rc3.8+dir B2-P, <30)",         29.62, 3.252,  7.512, "1L_c1",     BLUE),
    ("s10n12w (2L 3.6/3.4+dir)",                 31.51, 3.176,  7.238, "2L_tc",     PURPLE),
    ("s6n15w (1L C0=4+dir, ws8)",                29.17, 6.759, 15.651, "1L_c4",     GRAY),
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


fig = plt.figure(figsize=(23.4, 9.8), facecolor=SURF)
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.30, 1.18, 1.08], height_ratios=[1.06, 1.04], hspace=0.42, wspace=0.22)
ax_b = fig.add_subplot(gs[:, 0])
ax_a = fig.add_subplot(gs[:, 1])
ax_w = fig.add_subplot(gs[0, 2])
ax_k = fig.add_subplot(gs[1, 2])

# =========================================================================
# PANEL 1: SrTiO3 B200 (100% ACTUAL MEASURED, THROUGH ROUND ws15)
# =========================================================================
ax = ax_b
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.42, 6.4), 0.58, MUST - 6.4, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

stairs(ax, front([(c, e) for _, e, c in PREV_B200]), color=GRAY, lw=1.2, ls=":", zorder=1)
stairs(ax, front(PREV_WS14_B200), color=GRAY, lw=1.4, ls="--", zorder=2)

meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.5, zorder=3)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([b2], [vf], s=80, color=BLUE, edgecolor=SURF, lw=1.4, zorder=6)
    elif kind == "ws_v15_win":
        ax.scatter([b2], [vf], s=135, color=RED, edgecolor=SURF, lw=1.4, zorder=8)
    elif kind == "ws_v15_rec":
        ax.scatter([b2], [vf], s=180, marker="*", color=RED, edgecolor=SURF, lw=0.9, zorder=8)
    elif kind == "ws_v15_alt":
        ax.scatter([b2], [vf], s=76, color=RED, alpha=0.72, edgecolor=SURF, lw=1.2, zorder=6)
    elif kind == "ws_quad":
        ax.scatter([b2], [vf], s=104, marker="s", color=TEAL, edgecolor=SURF, lw=1.2, zorder=7)
    elif kind == "ws_b2r":
        ax.scatter([b2], [vf], s=104, marker="D", color=ORANGE, edgecolor=SURF, lw=1.2, zorder=7)
    elif kind == "ws_2L_tc":
        ax.scatter([b2], [vf], s=118, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws_1L_c1":
        ax.scatter([b2], [vf], s=68, marker="D", color=TEAL, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=60, marker="^", color=GREEN, edgecolor=SURF, lw=1.2, zorder=5)
    else:
        ax.scatter([b2], [vf], s=50, color=INK2, alpha=0.72, edgecolor=SURF, lw=1.1, zorder=4)

ax.text(2.18, 86.0,
        "Verified V15 (round ws15, B200 drift <= 0.12%):\n"
        "• s14n13 (NEW FASTEST <40!): 37.4 @ 0.920 ns B200 (A3 TL+Cv1)\n"
        "• s14n12 (NEW PARETO!): 10.44 / 7.39 @ 2.140 ns (-0.061 vs s10n10!)\n"
        "• s14n11 (NEW PARETO!): 10.23 / 7.22 @ 2.167 ns (-0.057 vs s12b10!)\n"
        "• s15n14 (L=1+quad): 14.40 @ 2.137 ns / 4.922 A100-40GB\n"
        "• s15n16 (L=2+quad): 9.38 @ 2.685 (k0b quad=0.624; V16 l0-vec1\n"
        "  s15n17 hits 8.42 / 5.76 WITHOUT quad k0b tax!!)\n"
        "• NO-L0 B2-R v1: 18.0@2.59, 13.5@2.52 (b2r_fwd split -> V16!)",
        fontsize=6.30, color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5", edgecolor=RED, lw=0.9, alpha=0.95), zorder=9)

ANN_B200 = [
    ("s14n13: 37.4 @ 0.920!!",  (0.920, 37.43), (1.14, 72.0),  "left",  RED,    True),
    ("s10n05: 35.3 @ 0.937",    (0.937, 35.32), (1.28, 55.0),  "left",  BLUE,   True),
    ("s10n06: 32.1 @ 1.019",    (1.019, 32.11), (1.36, 42.5),  "left",  BLUE,   True),
    ("s12b14: 30.3 @ 1.048",    (1.048, 30.30), (1.52, 34.5),  "left",  BLUE,   True),
    ("s8n02: 20.8 @ 1.378",     (1.378, 20.80), (0.46, 24.5),  "left",  BLUE,   True),
    ("s10n08: 18.9 @ 1.519!",   (1.519, 18.86), (0.46, 18.6),  "left",  BLUE,   True),
    ("s15n27 B2-R: 27.6 @ 1.76",(1.757, 27.61), (2.25, 29.2),  "left",  ORANGE, False),
    ("s15n14 quad: 14.4 @ 2.14",(2.137, 14.40), (1.15, 14.2),  "left",  TEAL,   True),
    ("s15n26 B2-R: 13.5 @ 2.52",(2.520, 13.47), (2.92, 16.4),  "left",  ORANGE, False),
    ("s15n21 B2-R: 18.0 @ 2.59",(2.592, 18.03), (2.92, 20.5),  "left",  ORANGE, False),
    ("s15n11 B2-R: 11.1 @ 3.21",(3.208, 11.05), (3.50, 12.6),  "left",  ORANGE, False),
    ("s9n02: 11.9 @ 2.05",      (2.048, 11.89), (1.20, 11.8),  "left",  PURPLE, True),
    ("s14n12: 10.4 @ 2.14!!",   (2.140, 10.44), (1.20, 10.4),  "left",  RED,    True),
    ("s14n11: 10.2 @ 2.17!!",   (2.167, 10.23), (1.20,  9.35), "left",  RED,    True),
    ("s12b10: 9.76 @ 2.22",     (2.224,  9.76), (3.10,  8.75), "left",  PURPLE, False),
    ("s12b11: 9.21 @ 2.29",     (2.288,  9.21), (1.20,  8.35), "left",  PURPLE, False),
    ("s15n16 quad: 9.38 @ 2.69",(2.685,  9.38), (3.12,  9.95), "left",  TEAL,   False),
    ("s10n20: 8.64 @ 2.36",     (2.361,  8.64), (1.20,  7.55), "left",  PURPLE, False),
    ("s12b12: 8.16 @ 2.46!",    (2.460,  8.16), (1.20,  6.85), "left",  PURPLE, True),
    ("s10n19: 7.65 @ 2.68",     (2.675,  7.65), (2.98,  7.75), "left",  PURPLE, True),
    ("s12b09: 7.44 @ 2.88!",    (2.878,  7.44), (3.08,  6.72), "left",  PURPLE, True),
    ("2L40 (7.53 @ 4.15)",      (4.150,  7.53), (4.20,  7.05), "left",  INK2,   False),
]
for lab, xy, xyt, ha, col, bold in ANN_B200:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.45, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.70, alpha=0.65))

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(0.920 & 0.937 ns!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.4, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 4.95)
ax.set_ylim(6.30, 90)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60, 80])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (LOUPT_WS V15, 100% measured)", loc="left", fontsize=11.3, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (320K atoms, 2 opposite-order passes, <= 0.12% drift)", fontsize=8.6, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (100% ACTUAL MEASURED, SKUs EXPLICITLY NOTED)
# =========================================================================
ax = ax_a
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.30), 4.0, MUST - 6.30, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

stairs(ax, front(PREV_WS14_A100), color=GRAY, lw=1.4, ls="--", zorder=2)
meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.5, zorder=3)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([a1], [vf], s=80, color=BLUE, edgecolor=SURF, lw=1.4, zorder=6)
    elif kind == "ws_v15_win":
        ax.scatter([a1], [vf], s=135, color=RED, edgecolor=SURF, lw=1.4, zorder=8)
    elif kind == "ws_v15_rec":
        ax.scatter([a1], [vf], s=180, marker="*", color=RED, edgecolor=SURF, lw=0.9, zorder=8)
    elif kind == "ws_v15_alt":
        ax.scatter([a1], [vf], s=76, color=RED, alpha=0.72, edgecolor=SURF, lw=1.2, zorder=6)
    elif kind == "ws_quad":
        ax.scatter([a1], [vf], s=104, marker="s", color=TEAL, edgecolor=SURF, lw=1.2, zorder=7)
    elif kind == "ws_b2r":
        ax.scatter([a1], [vf], s=104, marker="D", color=ORANGE, edgecolor=SURF, lw=1.2, zorder=7)
    elif kind == "ws_2L_tc":
        ax.scatter([a1], [vf], s=118, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)
    elif kind == "ws_1L_c1":
        ax.scatter([a1], [vf], s=68, marker="D", color=TEAL, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=60, marker="^", color=GREEN, edgecolor=SURF, lw=1.2, zorder=5)
    else:
        ax.scatter([a1], [vf], s=50, color=INK2, alpha=0.72, edgecolor=SURF, lw=1.1, zorder=4)

ANN_A100 = [
    ("s8n01: 35.7 @ 1.81 (80G)",       (1.805, 35.71), (2.25, 51.5),  "left",  BLUE,   True),
    ("s14n13: 37.4 @ 2.00 (40G!)",     (1.997, 37.43), (2.75, 44.5),  "left",  RED,    True),
    ("s10n06: 32.1 @ 2.03",            (2.029, 32.11), (2.90, 36.2),  "left",  BLUE,   True),
    ("s12b14: 30.3 @ 2.18",            (2.182, 30.30), (3.10, 30.8),  "left",  BLUE,   False),
    ("s8n02: 20.8 @ 3.04",             (3.037, 20.80), (1.28, 22.8),  "left",  BLUE,   True),
    ("s10n08: 18.9 @ 3.33!",           (3.333, 18.86), (1.28, 18.4),  "left",  BLUE,   True),
    ("s15n27 B2-R: 27.6 @ 3.83",       (3.830, 27.61), (5.20, 27.6),  "left",  ORANGE, False),
    ("s15n14 quad: 14.4 @ 4.92 (40G!)",(4.922, 14.40), (1.28, 14.2),  "left",  TEAL,   True),
    ("s15n21 B2-R: 18.0 @ 5.59",       (5.586, 18.03), (6.50, 19.6),  "left",  ORANGE, False),
    ("s15n26 B2-R: 13.5 @ 5.81",       (5.811, 13.47), (6.70, 15.8),  "left",  ORANGE, False),
    ("s9n02: 11.9 @ 4.62",             (4.624, 11.89), (1.28, 11.9),  "left",  PURPLE, True),
    ("s10n10: 10.5 @ 4.92 (80G)",      (4.922, 10.53), (1.28, 10.4),  "left",  PURPLE, True),
    ("s14n12: 10.4 @ 5.01 (40G!!)",    (5.006, 10.44), (6.55, 12.0),  "left",  RED,    True),
    ("s14n11: 10.2 @ 5.06 (40G!!)",    (5.061, 10.23), (6.65, 10.4),  "left",  RED,    True),
    ("s12b10: 9.76 @ 5.16",            (5.155,  9.76), (1.28,  9.15), "left",  PURPLE, False),
    ("s15n16 quad: 9.38 @ 6.21",       (6.211,  9.38), (7.30,  9.35), "left",  TEAL,   False),
    ("s10n20: 8.64 @ 5.29",            (5.294,  8.64), (1.28,  8.15), "left",  PURPLE, False),
    ("s12b12: 8.16 @ 5.74!",           (5.739,  8.16), (1.28,  7.25), "left",  PURPLE, True),
    ("s10n19: 7.65 @ 6.11",            (6.106,  7.65), (7.10,  7.60), "left",  PURPLE, True),
    ("s12b09: 7.44 @ 6.66!",           (6.661,  7.44), (7.20,  6.72), "left",  PURPLE, True),
    ("2L40 (7.53 @ 8.65)",             (8.650,  7.53), (8.60,  7.05), "left",  INK2,   False),
]
for lab, xy, xyt, ha, col, bold in ANN_A100:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.45, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.70, alpha=0.65))

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.6, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s14n12 10.44 = 5.006 A40,\n-0.184 ns vs s12b10 on SAME A40!\ns15n14 14.40 = 4.922 A40!)", (5.0, 0.98),
            xycoords=("data", "axes fraction"), xytext=(6, -54), textcoords="offset points",
            fontsize=6.65, color=GREEN, fontweight="bold")

ax.set_xlim(1.20, 10.6)
ax.set_ylim(6.30, 60)
ax.set_yticks([7, 8, 9, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (SXM4-40GB ws15/13 + SXM4-80GB ws12 + PCIe ws14)", loc="left", fontsize=10.3, color=INK, fontweight="bold")
ax.set_xlabel("A100 ns / atom-step (SKUs labeled; SXM4-40GB <= 0.31% drift)", fontsize=8.3, color=INK2)

# =========================================================================
# PANEL 3 TOP: Water Verified B200 & A100 Pareto (331,776 atoms, < 34 bar!)
# =========================================================================
ax = ax_w
style(ax)
ax.axhline(WATER_BAR, color=RED, lw=1.3, ls="--", zorder=2)
ax.annotate("water bar 34.0 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"),
            xytext=(-2, 4), textcoords="offset points", fontsize=7.4, color=RED, ha="right", fontweight="bold")

new_w = [(b2, vf) for _, vf, b2, _, kind, _ in WATER_MEAS]
stairs(ax, front(new_w), color=BLUE, lw=2.4, zorder=3)

for lab, vf, b2, a1, kind, col in WATER_MEAS:
    mk = "*" if kind in ("2L_tc", "1L_nol0_w") else ("^" if kind == "1L_nol0" else ("D" if kind in ("b2r_new", "1L_nodir", "1L_c1", "1L_c4") else "s"))
    sz = 175 if kind == "1L_nol0_w" else (115 if kind == "b2r_new" else (96 if kind in ("2L_tc", "1L_nodir") else 74))
    ax.scatter([b2], [vf], s=sz, marker=mk, color=col, edgecolor=SURF, lw=1.1, zorder=8 if kind in ("1L_nol0_w", "b2r_new") else 6)

ANN_W = [
    ("s11n23w (NO-L0 rc4.0): 34.4 @ 1.89",                  (1.893, 34.38), (1.02, 36.40), "left",  GREEN,  False),
    ("s12b06w NO-L0 rc4.2 (V14!):\n33.26 @ 1.998 B200 / 4.29 A100", (1.998, 33.26), (2.75, 36.10), "left",  RED,    True),
    ("s11n21w NO-dir: 31.9 @ 2.58",                         (2.577, 31.90), (1.02, 32.35), "left",  BLUE,   True),
    ("s11n20w NO-dir:\n31.3 @ 2.62 (A40: 6.00)",            (2.623, 31.30), (1.02, 30.55), "left",  BLUE,   True),
    ("s15n25w NO-L0 rc3.3 B2-R v1:\n31.48 @ 2.70 (2.58 dg1; L1=0.98!)", (2.697, 31.48), (3.55, 33.05), "left", ORANGE, True),
    ("s15n02w B2-R rc3.6: 31.9 @ 2.84",                     (2.835, 31.87), (3.85, 31.60), "left",  ORANGE, False),
    ("s15n01w B2-R rc4.2: 31.2 @ 3.13",                     (3.127, 31.16), (3.85, 30.35), "left",  ORANGE, False),
    ("s10n15w: 30.4 @ 3.06",                                (3.055, 30.36), (1.02, 28.75), "left",  BLUE,   True),
    ("s10n02w (<30):\n29.6 @ 3.25 (A40: 7.51)",             (3.252, 29.62), (2.60, 27.85), "left",  BLUE,   True),
    ("s6n15w: 29.2 @ 6.76",                                 (6.759, 29.17), (5.00, 28.10), "left",  GRAY,   False),
]
for lab, xy, xyt, ha, col, bold in ANN_W:
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=6.10, color=col, ha=ha, va="center",
                fontweight="bold" if bold else "normal",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.68, alpha=0.68))

ax.axvline(2.0, color=GREEN, lw=1.1, ls=":", zorder=1)
ax.set_xlim(0.96, 7.15)
ax.set_ylim(27.1, 37.8)
ax.set_title("Water — B200 & A100 (V15 B2-R v1 measured; V16 b2r_fwd split next!)", loc="left", fontsize=9.4, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (331,776 atoms, <= 0.03% drift)", fontsize=8.3, color=INK2)
ax.set_ylabel("valid F RMSE, meV/A", fontsize=8.5, color=INK2)

# =========================================================================
# PANEL 3 BOTTOM: Verified B200 Kernel Anatomy (ws15 wins + V16 targets!)
# =========================================================================
ax = ax_k
style(ax)
BARS = [
    ("s14n13 TL+Cv1 (37.4!)",   [0.009, 0.238, 0.435, 0.102, 0.198, 0.008], 0.920),
    ("s15n14 L1+quad (14.4)",   [0.207, 0.378, 0.461, 0.104, 0.371, 0.694], 2.137),
    ("s14n12 TL+Cv1 (10.4!)",   [0.128, 0.627, 0.436, 0.294, 0.480, 0.256], 2.140),
    ("s12b10 full (9.76)",      [0.128, 0.628, 0.525, 0.294, 0.478, 0.256], 2.224),
    ("s15n16 L2+quad (9.38)",   [0.178, 0.644, 0.461, 0.294, 0.563, 0.624], 2.685),
    ("s12b06w NO-L0 B2-P",      [0.008, 0.599, 0.680, 0.267, 0.511, 0.008], 2.008),
    ("s15n25w NO-L0 B2-R v1",   [0.008, 0.439, 1.770, 0.261, 0.278, 0.008], 2.697),
]
SEG_COLS = [TEAL, BLUE, PURPLE, GREEN, ORANGE, RED]
SEG_LABS = ["k0", "l1f", "a3 / b2p / b2r", "dG", "l1b", "k0b"]
ys = list(range(len(BARS)))
for yi, (name, segs, tot_m) in enumerate(BARS):
    s_sum = sum(segs)
    scale = tot_m / s_sum if s_sum > 0 else 1.0
    left = 0.0
    for val, col in zip(segs, SEG_COLS):
        w = val * scale
        ax.barh(yi, w, left=left, height=0.62, color=col, edgecolor=SURF, lw=0.6)
        left += w
    ax.text(left + 0.06, yi, f"{tot_m:.3f} ns", va="center", ha="left", fontsize=7.1, color=INK, fontweight="bold")
ax.set_yticks(ys)
ax.set_yticklabels([b[0] for b in BARS], fontsize=7.1, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 3.65)
ax.set_xlabel("B200 ns / atom-step (measured total, round ws15)", fontsize=8.4, color=INK2)
ax.set_title("LOUPT_WS V15 B200 anatomy (note B2-R 1.77 ns & quad k0b 0.62-0.69 ns!)", loc="left", fontsize=9.2, color=INK, fontweight="bold")
ax.legend([Rectangle((0, 0), 1, 1, facecolor=c) for c in SEG_COLS], SEG_LABS,
          loc="upper right", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=6.9, ncol=2, handlelength=1.1)

handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="LOUPT_WS: 2L B2-V (SIMT)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=PURPLE, markersize=11, label="LOUPT_WS: 2L L=2 C=16 (TC)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=RED, markersize=12, label="New ws15 A3 TL+Cv1 winners (s14n11/12/13)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL, markersize=7.5, label="New ws15 --l0-quad 1 (s15n14/16)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markersize=7.5, label="New ws15 NO-L0 B2-R v1"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=GREEN, markersize=7.5, label="NO-L0 Water / V16 1L"),
    Line2D([0], [0], color=GRAY, lw=1.4, ls="--", label="Previous ws14 front"),
]
fig.suptitle("Loup-T Verified Pareto Frontier — LOUPT_WS V15 through Round ws15 (4 Dec 2026, 100% Actual Measured B200 & A100)",
             y=0.985, fontsize=12.0, fontweight="bold", color=INK)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4,
           frameon=False, fontsize=7.9, columnspacing=1.2, handletextpad=0.5)

out = os.path.join(HERE, "pareto_3dec_m.png")
fig.subplots_adjust(top=0.845, bottom=0.08, left=0.045, right=0.985)
fig.savefig(out, dpi=180, facecolor=SURF)
print("wrote", out)
