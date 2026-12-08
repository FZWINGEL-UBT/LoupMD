"""Loup-T Pareto front, 3 Dec 2026 evening:
- Panel 1: SrTiO3 on B200 (320K atoms, verified measured LOUPT_WS V2 + V16 vs afternoon baseline, plus new trained architectures pending round ws4).
- Panel 2: SrTiO3 on A100 (320K atoms, actual measured A100 timings from ws2/ws3/ws1 — best of V2/V3 per model).
- Panel 3: Water (< 34 meV/A bar; s4n15 32.06 meV/A + round kx, pending round ws4 timing).

Run: python pareto_3dec_c.py (writes pareto_3dec_c.png beside this file).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, GRAY, RED, PURPLE = "#1d6fd0", "#ea6526", "#16967f", "#9b9a94", "#c23b22", "#7c3aed"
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

# Verified MEASURED 3 Dec evening B200 & A100 points (320K atoms, 2 opposite-order passes):
# (label, valid_F, b200_ns, a100_ns, kind)  kind in {"ws_2L", "v16_1L", "anchor_2L"}
STO_MEAS = [
    ("s3n05 (2L l1 diet)",         37.26, 0.957, 2.022, "ws_2L"),
    ("s3n06 (+l0c1 3.3)",          31.96, 1.221, 2.730, "ws_2L"),
    ("s2n6 (2L l1 full)",          29.38, 1.243, 2.454, "ws_2L"),
    ("s3n13 (2L l2 diet)*",        28.84, 1.458, 3.288, "ws_2L"),
    ("s4n04 (2L l1 r0=5.5+t)",     20.33, 1.672, 3.738, "ws_2L"),  # A100 best = V3 3.738 (V2 3.930)
    ("s3n01 (1L l2 r0=5.5, V16)",  15.46, 1.956, 4.813, "v16_1L"),
    ("s4n03 (2L l1 full r0=5.5)",  18.24, 1.987, 4.278, "ws_2L"),  # A100 best = V3 4.278 (V2 4.453)
    ("s3n14 (2L l2+l0c1)*",        19.77, 2.083, 4.382, "ws_2L"),
    ("spn0 (1L l2+t, V16)",        14.54, 2.199, 5.384, "v16_1L"),
    ("s4n02 (2L l2 r0=5.5+t)",     14.35, 2.538, 5.568, "ws_2L"),
    ("2L36 (kob)",                  9.07, 3.450, 7.200, "anchor_2L"),
    ("kt6 (2L36+t)",                8.23, 3.710, 7.750, "anchor_2L"),
    ("2L40 (koa)",                  7.53, 4.150, 8.650, "anchor_2L"),
]

# Free 0-FLOP --r0-short 3.5 spline-fold upgrades (identical runtime kernel to parent; pending direct ws4 check):
# (label, valid_F, parent_valid_F, b200_ns, a100_ns)
STO_R0S = [
    ("s6n01 (+r0s 3.5)", 19.08, 20.33, 1.672, 3.738),
    ("s6n02 (+r0s 3.5)", 17.54, 18.24, 1.987, 4.278),
    ("s6n03 (+r0s 3.5)", 13.49, 14.35, 2.538, 5.568),
]

# New trained architectures — NOT YET TIMED on B200/A100 (pending round ws4 on LOUPT_WS V4):
# (label, valid_F, b200_lo, b200_hi, a100_lo, a100_hi, is_melt)
STO_PENDING = [
    ("s5n04 (B2-P q2d1, no shell!)", 10.57, 1.70, 2.20, 4.00, 5.00, False),
    ("l0r2_04 (1L r65+35+dir)",      11.14, 1.60, 2.10, 3.80, 4.80, False),
    ("s5n03 (B2-P q1 rc6.5)",        11.34, 1.85, 2.35, 4.20, 5.30, False),
    ("s4n12 (1L r55+dir, nt)",       12.84, 1.45, 1.85, 3.50, 4.40, False),
    ("s4n13 (1L+dir melt)*",         16.93, 1.55, 2.00, 3.70, 4.70, True),
]

# Water (all pending direct B200 timing in round ws4):
# (label, valid_F, lo, hi, is_new)
WATER_PTS = [
    ("s4n15 (1L r55+dir+t, new!)", 32.06, 1.50, 2.20, True),
    ("kx16 (rc 4.5+t)",            32.34, 2.74, 3.49, False),
    ("kx12 (rc 4.5)",              32.76, 2.49, 3.24, False),
    ("kx14 (rc 4.0+t)",            35.11, 2.32, 2.94, False),
    ("kx13 (rc 4.0)",              36.49, 2.07, 2.69, False),
    ("s5n12 (B2-Q, nol0)",         36.85, 1.60, 2.30, False),
    ("kx15 (rc 3.6+t)",            39.18, 2.05, 2.59, False),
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


fig, axes = plt.subplots(1, 3, figsize=(20.5, 7.8), facecolor=SURF, gridspec_kw={"width_ratios": [1.35, 1.15, 0.85]})

# =========================================================================
# PANEL 1: SrTiO3 B200
# =========================================================================
ax = axes[0]
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.45, 6.5), 0.55, MUST - 6.5, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

# Previous afternoon frontier (gray dashed)
prev_fr = front([(c, e) for _, e, c in PREV_B200])
stairs(ax, prev_fr, color=GRAY, lw=1.6, ls="--", zorder=1)
ax.scatter([c for _, _, c in PREV_B200 if c <= 4.3], [e for _, e, c in PREV_B200 if c <= 4.3],
           s=28, color=GRAY, alpha=0.65, zorder=2)
ax.annotate("kyc2 shell\n11.25 @ 3.66", (3.66, 11.25), xytext=(6, 4), textcoords="offset points",
            fontsize=7.2, color=GRAY, ha="left")
ax.annotate("afternoon front\n(3 Dec 16:00)", (2.41, 14.23), xytext=(2.85, 29.5), textcoords="data",
            fontsize=7.5, color=GRAY, ha="left",
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.8, connectionstyle="arc3,rad=-0.15"))

# New measured frontier (solid blue)
meas_pts = [(b2, vf) for _, vf, b2, _, _ in STO_MEAS]
stairs(ax, front(meas_pts), color=BLUE, lw=2.4, zorder=3)

# Frontier including 0-FLOP r0-short & pending V4 estimates (dashed orange)
proj_pts = meas_pts + [(b2, vf) for _, vf, _, b2, _ in STO_R0S] + [((lo + hi) / 2, vf) for _, vf, lo, hi, _, _, m in STO_PENDING if not m]
stairs(ax, front(proj_pts), color=ORANGE, lw=1.8, ls=(0, (4, 3)), zorder=2)

for lab, vf, b2, _, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([b2], [vf], s=72, color=BLUE, edgecolor=SURF, lw=1.5, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([b2], [vf], s=78, marker="^", color=GREEN, edgecolor=SURF, lw=1.5, zorder=5)
    else:
        ax.scatter([b2], [vf], s=55, color=BLUE, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

# Free --r0-short 3.5 vertical upgrades
for lab, vf, pvf, b2, _ in STO_R0S:
    ax.annotate("", xy=(b2, vf), xytext=(b2, pvf), arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.4), zorder=6)
    ax.scatter([b2], [vf], s=85, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)

# Pending V4 architectures (range bars + hollow diamonds)
for lab, vf, lo, hi, _, _, is_melt in STO_PENDING:
    col = RED if is_melt else ORANGE
    ax.plot([lo, hi], [vf, vf], color=col, lw=2.2, solid_capstyle="round", zorder=4)
    ax.scatter([(lo + hi) / 2], [vf], s=68, marker="P" if is_melt else "D", facecolor=SURF, edgecolor=col, lw=1.8, zorder=6)

# Clean, zero-overlap data-coordinate annotations with subtle leader lines where dense
ANN_B200 = [
    ("s3n05: 37.3 @ 0.957 ns",    (0.957, 37.26), (1.35, 58.0),  "left",  BLUE,   True,  True),
    ("s3n06 (32.0)",              (1.221, 31.96), (0.50, 31.5),  "left",  BLUE,   False, True),
    ("s2n6 (29.4)",               (1.243, 29.38), (0.50, 25.0),  "left",  BLUE,   False, True),
    ("s3n13* (28.8)",             (1.458, 28.84), (1.62, 46.0),  "left",  BLUE,   False, True),
    ("s4n04 (20.3)",              (1.672, 20.33), (1.76, 29.5),  "left",  BLUE,   False, True),
    ("s6n01: 19.1 (+r0s)",        (1.672, 19.08), (0.50, 19.2),  "left",  PURPLE, True,  True),
    ("s4n03 (18.2)",              (1.987, 18.24), (2.28, 24.5),  "left",  BLUE,   False, True),
    ("s6n02 (17.5)",              (1.987, 17.54), (2.42, 19.0),  "left",  PURPLE, False, True),
    ("s3n01 (15.5, V16)",         (1.956, 15.46), (2.52, 16.4),  "left",  GREEN,  False, True),
    ("spn0 (14.5, V16)",          (2.199, 14.54), (2.82, 14.9),  "left",  GREEN,  False, True),
    ("s4n02 (14.4)",              (2.538, 14.35), (2.98, 21.5),  "left",  BLUE,   False, True),
    ("s6n03: 13.5 (+r0s)",        (2.538, 13.49), (2.82, 12.2),  "left",  PURPLE, False, True),
    ("2L36 (9.07)",               (3.450,  9.07), (3.35,  8.1),  "right", INK2,   False, False),
    ("kt6 (8.23)",                (3.710,  8.23), (3.80,  8.8),  "left",  INK2,   False, False),
    ("2L40 (7.53)",               (4.150,  7.53), (4.05,  6.9),  "right", INK2,   False, False),
    ("s4n13 melt* (16.9)",        (1.775, 16.93), (0.50, 15.6),  "left",  RED,    False, True),
    ("s4n12 (12.8, 1L+dir)",      (1.650, 12.84), (0.50, 12.8),  "left",  ORANGE, False, True),
    ("l0r2_04: 11.1 (r65+35+dir)",(1.850, 11.14), (0.50,  9.9),  "left",  ORANGE, True,  True),
    ("s5n03 (11.3, B2-P q1)",     (2.100, 11.34), (2.68, 10.1),  "left",  ORANGE, False, True),
    ("s5n04: 10.57 (B2-P q2d1!)", (1.950, 10.57), (0.50,  7.6),  "left",  ORANGE, True,  True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_B200:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.3, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.8, color=INK2, ha="right")
ax.axvline(1.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("1.0 ns B200 target\n(BROKEN: 0.957 ns!)", (1.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -20), textcoords="offset points", fontsize=7.8, color=GREEN, fontweight="bold")

ax.set_xlim(0.42, 4.45)
ax.set_ylim(6.4, 155)
ax.set_yticks([7, 10, 12, 15, 20, 30, 40, 60, 100, 150])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — B200 (320K atoms)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (model kernels, lower is faster)", fontsize=9, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 2: SrTiO3 A100 (Actual Measured A100 Times!)
# =========================================================================
ax = axes[1]
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((1.0, 6.4), 4.0, MUST - 6.4, facecolor=GREEN, alpha=0.06, edgecolor="none", zorder=0))

meas_a100 = [(a1, vf) for _, vf, _, a1, _ in STO_MEAS]
stairs(ax, front(meas_a100), color=BLUE, lw=2.4, zorder=3)
proj_a100 = meas_a100 + [(a1, vf) for _, vf, _, _, a1 in STO_R0S] + [((lo + hi) / 2, vf) for _, vf, _, _, lo, hi, m in STO_PENDING if not m]
stairs(ax, front(proj_a100), color=ORANGE, lw=1.8, ls=(0, (4, 3)), zorder=2)

for lab, vf, _, a1, kind in STO_MEAS:
    if kind == "ws_2L":
        ax.scatter([a1], [vf], s=72, color=BLUE, edgecolor=SURF, lw=1.5, zorder=5)
    elif kind == "v16_1L":
        ax.scatter([a1], [vf], s=78, marker="^", color=GREEN, edgecolor=SURF, lw=1.5, zorder=5)
    else:
        ax.scatter([a1], [vf], s=55, color=BLUE, alpha=0.75, edgecolor=SURF, lw=1.2, zorder=4)

for lab, vf, pvf, _, a1 in STO_R0S:
    ax.annotate("", xy=(a1, vf), xytext=(a1, pvf), arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.4), zorder=6)
    ax.scatter([a1], [vf], s=85, marker="*", color=PURPLE, edgecolor=SURF, lw=0.8, zorder=7)

for lab, vf, _, _, lo, hi, is_melt in STO_PENDING:
    col = RED if is_melt else ORANGE
    ax.plot([lo, hi], [vf, vf], color=col, lw=2.2, solid_capstyle="round", zorder=4)
    ax.scatter([(lo + hi) / 2], [vf], s=68, marker="P" if is_melt else "D", facecolor=SURF, edgecolor=col, lw=1.8, zorder=6)

ANN_A100 = [
    ("s3n05 (2.02 ns)",       (2.022, 37.26), (2.25, 42.5),  "left",  BLUE,   True,  True),
    ("s2n6 (2.45 ns)",        (2.454, 29.38), (1.42, 26.8),  "left",  BLUE,   False, True),
    ("s3n06 (2.73 ns)",       (2.730, 31.96), (3.00, 34.5),  "left",  BLUE,   False, True),
    ("s3n13* (3.29 ns)",      (3.288, 28.84), (3.60, 29.5),  "left",  BLUE,   False, True),
    ("s4n04 (3.74 ns V3)",    (3.738, 20.33), (4.05, 23.0),  "left",  BLUE,   False, True),
    ("s6n01: 19.1 (+r0s)",    (3.738, 19.08), (1.42, 19.2),  "left",  PURPLE, True,  True),
    ("s4n03 (4.28 ns V3)",    (4.278, 18.24), (5.25, 21.8),  "left",  BLUE,   False, True),
    ("s6n02 (17.5)",          (4.278, 17.54), (5.35, 18.3),  "left",  PURPLE, False, True),
    ("s3n01 (4.81 ns)",       (4.813, 15.46), (5.55, 16.0),  "left",  GREEN,  False, True),
    ("spn0 (5.38 ns)",        (5.384, 14.54), (6.05, 14.5),  "left",  GREEN,  False, True),
    ("s4n02 (5.57 ns)",       (5.568, 14.35), (6.30, 12.8),  "left",  BLUE,   False, True),
    ("s6n03 (13.5)",          (5.568, 13.49), (5.95, 11.4),  "left",  PURPLE, False, True),
    ("2L36 (9.07)",           (7.200,  9.07), (7.10,  8.1),  "right", INK2,   False, False),
    ("kt6 (8.23)",            (7.750,  8.23), (7.85,  8.8),  "left",  INK2,   False, False),
    ("2L40 (7.53)",           (8.650,  7.53), (8.55,  6.9),  "right", INK2,   False, False),
    ("s4n13 melt* (16.9)",    (4.200, 16.93), (1.42, 16.3),  "left",  RED,    False, True),
    ("s4n12 (12.84)",         (3.950, 12.84), (1.42, 12.9),  "left",  ORANGE, False, True),
    ("l0r2_04 (11.14)",       (4.300, 11.14), (1.42, 10.6),  "left",  ORANGE, False, True),
    ("s5n04 (10.57)",         (4.500, 10.57), (1.42,  8.7),  "left",  ORANGE, True,  True),
]
for lab, xy, xyt, ha, col, bold, arrow in ANN_A100:
    kw = dict(arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.65)) if arrow else {}
    ax.annotate(lab, xy, xytext=xyt, textcoords="data", fontsize=7.3, color=col,
                ha=ha, va="center", fontweight="bold" if bold else "normal", **kw)

for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
    ax.axhline(v, color=INK2, lw=1.0, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
    ax.annotate(name, (0.99, v), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                fontsize=7.8, color=INK2, ha="right")
ax.axvline(5.0, color=GREEN, lw=1.3, ls=(0, (3, 2)), zorder=1)
ax.annotate("5.0 ns A100 goal\n(s3n05: 2.02 ns;\ns6n01: 3.74 ns!)", (5.0, 0.98), xycoords=("data", "axes fraction"),
            xytext=(5, -30), textcoords="offset points", fontsize=7.5, color=GREEN, fontweight="bold")

ax.set_xlim(1.25, 9.2)
ax.set_ylim(6.4, 65)
ax.set_yticks([7, 10, 12, 15, 20, 30, 40, 60])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 — A100 (actual measured)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("A100 ns / atom-step (model kernels, lower is faster)", fontsize=9, color=INK2)

# =========================================================================
# PANEL 3: Water (< 34 meV/A bar)
# =========================================================================
ax = axes[2]
style(ax)
ax.add_patch(Rectangle((0.5, 20), 3.7, WATER_BAR - 20, facecolor=GREEN, alpha=0.07, edgecolor="none", zorder=0))

for lab, vf, lo, hi, is_new in WATER_PTS:
    col = GREEN if is_new else ORANGE
    ax.plot([lo, hi], [vf, vf], color=col, lw=2.2, solid_capstyle="round", zorder=4)
    ax.scatter([(lo + hi) / 2], [vf], s=78 if is_new else 56,
               marker="D" if is_new else "o", facecolor=SURF, edgecolor=col, lw=2.0, zorder=6)

OFF_W = {
    "s4n15 (1L r55+dir+t, new!)": (1.85, 32.06, (0, -16),  "center", GREEN),
    "kx16 (rc 4.5+t)":            (3.115, 32.34, (0, -14), "center", ORANGE),
    "kx12 (rc 4.5)":              (2.865, 32.76, (0, 8),   "center", ORANGE),
    "kx14 (rc 4.0+t)":            (2.63,  35.11, (0, -13), "center", ORANGE),
    "kx13 (rc 4.0)":              (2.38,  36.49, (22, 6),  "left",   ORANGE),
    "s5n12 (B2-Q, nol0)":         (1.95,  36.85, (-12, 8), "right",  INK2),
    "kx15 (rc 3.6+t)":            (2.32,  39.18, (0, 7),   "center", ORANGE),
}
for lab, (x, y, xyoff, ha, col) in OFF_W.items():
    ax.annotate(lab, (x, y), xytext=xyoff, textcoords="offset points", fontsize=7.3, color=col,
                ha=ha, fontweight="bold" if "s4n15" in lab else "normal")

stairs(ax, front([((lo + hi) / 2, vf) for _, vf, lo, hi, _ in WATER_PTS]), color=GREEN, lw=1.8, ls=(0, (4, 3)), zorder=2)
ax.axhline(WATER_BAR, color=GREEN, lw=1.2, ls=(0, (5, 3)), zorder=1)
ax.annotate("water bar < 34 meV/A", (0.98, WATER_BAR), xycoords=("axes fraction", "data"), xytext=(-2, 3),
            textcoords="offset points", fontsize=7.8, color=GREEN, ha="right", fontweight="bold")
ax.text(0.04, 0.05,
        "Training now (s5n11 & s6n13-16):\n"
        "- s5n11: B2-P q2d1 + r0=5.5 (loss 0.15 @ ep300)\n"
        "- s6n13-16: + r0-short 3.5 + B2-P\n"
        "All water points timed in round ws4\n"
        "on LOUPT_WS V4 (S=2, 192K atoms).",
        transform=ax.transAxes, fontsize=7.6, color=INK2, va="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f4f3ef", edgecolor=GRID, lw=0.8))

ax.set_xlim(0.9, 4.1)
ax.set_ylim(24, 42)
ax.set_title("Water (estimates; timed in ws4)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (estimated range)", fontsize=9, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A", fontsize=9, color=INK2)

h = [
    Line2D([], [], color=BLUE, lw=2.4, marker="o", ms=7, mec=SURF, label="2L B2-V measured (LOUPT_WS V2/V3; solid front)"),
    Line2D([], [], color=GREEN, lw=0, marker="^", ms=8, mec=SURF, label="1L measured (V16)"),
    Line2D([], [], color=PURPLE, lw=0, marker="*", ms=10, mec=SURF, label="+ 0-FLOP --r0-short 3.5 spline fold (s6n01-03)"),
    Line2D([], [], color=ORANGE, lw=2.0, ls=(0, (4, 3)), marker="D", ms=6.5, mfc=SURF, mec=ORANGE,
           label="New trained 1L / B2-P architectures (est. V4 range, pending ws4)"),
    Line2D([], [], color=RED, lw=2.0, marker="P", ms=7.5, mfc=SURF, mec=RED, label="Melt-trained (* = passed 0/6 blown 900->5000 K MD)"),
    Line2D([], [], color=GRAY, lw=1.6, ls="--", marker="o", ms=5, alpha=0.7, label="Afternoon baseline front (3 Dec 16:00)"),
]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8.3, labelcolor=INK2, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Loup-T Pareto Frontier — 3 Dec 2026 Evening (Sub-1 ns B200 Broken + B2-P / 2-Radius L0 Breakthroughs)",
             x=0.012, y=0.915, ha="left", fontsize=13.2, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.89))

out_path = os.path.join(HERE, "pareto_3dec_c.png")
fig.savefig(out_path, dpi=160, facecolor=SURF)
print("Saved", out_path)
