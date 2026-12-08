"""Loup-T Pareto front, 3 Dec 2026 afternoon: the owner's new bars (ideally < 20, must be < 40 meV/A), B200 axis.

Measured B200 points: kernel ns/atom-step at ~320K atoms (rounds of 2 Dec late and 3 Dec m / p; model kernels only,
no list rebuilds or integration), valid F from the matching training runs (plans/fast-student-redesign.md).
Round kx shapes (one layer, cs4, pair tail) have no B200 timing yet: placed by estimate from measured B200 parts:
  one-layer lmax 2 pass, fitted on the measured 12 / 15 / 36-edge shapes: 1.04 + 0.0381 x edges ns
  cs4 (four learned layer-0 channels): x 1.05-1.11 (engine +4.6% / +11% with the fold, digest)
  pair tail 5.5 A: + 0.25 ns (k_v16_tail_tab, 8 lanes an atom, B200 round p)
  lmax 1 rc 3.6 over rc 3.3: x 1.08 (measured on the no-layer-0 pair 0.75 / 0.81); nb 8: x 1.05-1.20 (guess)
Water: no B200 timing of any one-layer water shape; placed with the SrTiO3 per-edge fit x 1.0-1.3 (nb 8, c0 2):
rough, read the error axis, not the position.
Run: mace env python pareto_3dec_b.py (writes the PNG beside this file)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, GRAY, RED = "#2a78d6", "#eb6834", "#1f9e89", "#8a8984", "#c2410c"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
IDEAL, MUST = 20.0, 40.0
CS4 = (1.05, 1.11)
TAIL = 0.25


def onel(edges):
    return 1.04 + 0.0381 * edges


def est(base, f=(1.0, 1.0), add=0.0):
    return base * f[0] + add, base * f[1] + add


# measured on the B200: (label, valid F, ns)
STO_MEAS_1L = [("lmax 1, layer 0, rc 3.3 (kx0)", 51.96, 1.09), ("lmax 2 K3 rc 3.3", 34.9, 1.50),
               ("L2_47: lmax 2 rc 4.7 (km0)", 14.23, 2.41), ("lmax 2 rc 5.0", 12.0, 2.98),
               ("L3_46: lmax 3 rc 4.6", 13.48, 2.69), ("lmax 3 rc 5.0", 10.1, 3.78),
               ("lmax 1, no layer 0, rc 3.3", 132.0, 0.75)]
STO_MEAS_2L = [("2L36 (kob, q16 0)", 9.07, 3.45), ("2L36 + tail 5.5 (kt6)", 8.23, 3.71), ("2L40 (koa)", 7.53, 4.15)]
# round kx, estimated B200 cost: (label, valid F, lo, hi, melt-trained)
STO_KX = [
    ("kx3 lmax 1 rc 3.3 cs4+t", 41.46, *est(1.09, CS4, TAIL), False),
    ("kx4 + nb 8", 39.51, *est(1.09, (CS4[0] * 1.05, CS4[1] * 1.20), TAIL), False),
    ("kx5 lmax 1 rc 3.6 cs4+t", 35.84, *est(1.09 * 1.08, CS4, TAIL), False),
    ("kx11 kx3 + melt data", 47.14, *est(1.09, CS4, TAIL), True),
    ("kx6 lmax 2 rc 3.3 cs4+t", 31.46, *est(onel(12), CS4, TAIL), False),
    ("kx7 lmax 2 rc 3.6 cs4+t", 25.70, *est(onel(15), CS4, TAIL), False),
    ("kx8 lmax 2 rc 4.0 cs4+t", 20.26, *est(onel(20), CS4, TAIL), False),
    ("kx9 lmax 2 rc 4.2 cs4+t", 17.14, *est(onel(22), CS4, TAIL), False),
    ("kx10 lmax 2 rc 4.7 cs4, melt", 16.82, *est(onel(36), CS4), True),
]
WATER_KX = [
    ("kx12 rc 4.5", 32.76, *est(onel(38), (1.0, 1.3)), False),
    ("kx16 rc 4.5 + t", 32.34, *est(onel(38), (1.0, 1.3), TAIL), False),
    ("kx13 rc 4.0", 36.49, *est(onel(27), (1.0, 1.3)), False),
    ("kx14 rc 4.0 + t", 35.11, *est(onel(27), (1.0, 1.3), TAIL), False),
    ("kx15 rc 3.6 + t", 39.18, *est(onel(20), (1.0, 1.3), TAIL), False),
]

OFF = {"lmax 1, layer 0, rc 3.3 (kx0)": (-6, 5), "lmax 2 K3 rc 3.3": (-6, -12), "L2_47: lmax 2 rc 4.7 (km0)": (6, 3),
       "lmax 2 rc 5.0": (6, 3), "L3_46: lmax 3 rc 4.6": (-6, -12), "lmax 3 rc 5.0": (6, -10),
       "lmax 1, no layer 0, rc 3.3": (8, -13), "2L36 (kob, q16 0)": (-6, 5), "2L36 + tail 5.5 (kt6)": (-6, -12),
       "2L40 (koa)": (6, 3), "kx3 lmax 1 rc 3.3 cs4+t": (-6, 4), "kx4 + nb 8": (8, 4),
       "kx5 lmax 1 rc 3.6 cs4+t": (8, -11), "kx11 kx3 + melt data": (8, 2), "kx6 lmax 2 rc 3.3 cs4+t": (8, -3),
       "kx7 lmax 2 rc 3.6 cs4+t": (8, -3), "kx8 lmax 2 rc 4.0 cs4+t": (8, -3), "kx9 lmax 2 rc 4.2 cs4+t": (-8, -12),
       "kx10 lmax 2 rc 4.7 cs4, melt": (8, -2),
       "kx12 rc 4.5": (6, 4), "kx16 rc 4.5 + t": (6, -11), "kx13 rc 4.0": (-6, 4), "kx14 rc 4.0 + t": (6, -10),
       "kx15 rc 3.6 + t": (-6, 4)}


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
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def ann(ax, lab, c, e):
    off = OFF.get(lab, (6, 3))
    ax.annotate(lab, (c, e), xytext=off, textcoords="offset points", fontsize=7.5, color=INK2,
                ha="right" if off[0] < 0 else "left")


def bars(ax, x_lab=1.0):
    for v, name in ((IDEAL, "ideal < 20"), (MUST, "must < 40")):
        ax.axhline(v, color=INK2, lw=1, ls=(0, (6, 3)) if v == MUST else (0, (2, 2)), zorder=1)
        ax.annotate(name, (x_lab, v), xycoords=("axes fraction", "data"), xytext=(-4, 3), textcoords="offset points",
                    fontsize=7.5, color=INK2, ha="right")
    ax.axvline(1.0, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.annotate("1 ns target", (1.0, 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                textcoords="offset points", fontsize=7.5, color=INK2)


def plot_est(ax, rows):
    for lab, e, lo, hi, melt in rows:
        col = RED if melt else ORANGE
        ax.plot([lo, hi], [e, e], color=col, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([(lo + hi) / 2], [e], s=60, facecolor=SURF, edgecolor=col, lw=2, zorder=4,
                   marker="o" if not melt else "P")
        ann(ax, lab, (lo + hi) / 2, e)


def a100_axis(ax):
    sec = ax.secondary_xaxis("top", functions=(lambda x: x * 2.05, lambda x: x / 2.05))
    sec.set_xlabel("A100 ns / atom-step (B200 x 2.0-2.08, measured ratio)", fontsize=8, color=INK2)
    sec.tick_params(colors=INK2, labelsize=7.5)
    sec.spines["top"].set_color(GRID)


fig, axes = plt.subplots(1, 3, figsize=(19, 7.6), facecolor=SURF, gridspec_kw={"width_ratios": [1.35, 1.0, 0.62]})

# SrTiO3
ax = axes[0]
style(ax)
ax.set_yscale("log")
ax.add_patch(Rectangle((0.70, 8), 0.17, IDEAL - 8, facecolor=GREEN, alpha=0.10, edgecolor=GREEN, lw=1, ls="--",
                       zorder=0))
ax.annotate("budget goal of the ideas file\n(450-580 wi = 0.7-0.87 ns, < 20)", (0.50, 7.0), fontsize=7.5,
            color=GREEN, xytext=(0, 0), textcoords="offset points")
meas = [(c, e) for _, e, c in STO_MEAS_1L + STO_MEAS_2L]
stairs(ax, front(meas), color=BLUE, lw=2, zorder=2)
stairs(ax, front(meas + [((lo + hi) / 2, e) for _, e, lo, hi, melt in STO_KX if not melt]), color=ORANGE, lw=2,
       ls=(0, (4, 3)), zorder=2)
ax.scatter([c for _, _, c in STO_MEAS_1L], [e for _, e, _ in STO_MEAS_1L], s=70, marker="^", color=GREEN,
           edgecolor=SURF, lw=2, zorder=5)
ax.scatter([c for _, _, c in STO_MEAS_2L], [e for _, e, _ in STO_MEAS_2L], s=60, color=BLUE, edgecolor=SURF, lw=2,
           zorder=5)
for lab, e, c in STO_MEAS_1L + STO_MEAS_2L:
    ann(ax, lab, c, e)
plot_est(ax, STO_KX)
bars(ax)
ax.set_xlim(0.45, 4.5)
ax.set_ylim(6.5, 160)
ax.set_yticks([7, 10, 15, 20, 30, 40, 60, 100, 150])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3", loc="left", fontsize=11, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step, model kernels at ~320K atoms (lower is faster)", fontsize=8.5, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=8.5, color=INK2)
a100_axis(ax)

# Water
ax = axes[1]
style(ax)
plot_est(ax, WATER_KX)
stairs(ax, front([((lo + hi) / 2, e) for _, e, lo, hi, _ in WATER_KX]), color=ORANGE, lw=2, ls=(0, (4, 3)),
       zorder=2)
bars(ax)
ax.set_xlim(0.45, 4.5)
ax.set_ylim(15, 45)
ax.set_title("Water, one layer (round kx; no B200 timing yet)", loc="left", fontsize=11, color=INK,
             fontweight="bold")
ax.set_xlabel("B200 ns / atom-step, estimated from the SrTiO3 per-edge fit x 1.0-1.3", fontsize=8.5, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5, color=INK2)
a100_axis(ax)

axes[2].axis("off")
axes[2].text(0.0, 0.97, "\n".join([
    "Since the morning plot:",
    "- new bars (owner, 3 Dec): ideally < 20,",
    "  must be < 40 meV/A; the B200 < 1 ns",
    "  is the open goal, A100 <= 5 ns nearly met",
    "- round kx: one layer, cs4 (4 learned",
    "  layer-0 channels), pair tail 5.5 A, --q16 0",
    "- under 40 at an estimated 1.4-1.6 ns:",
    "  lmax 1 cs4 + tail with nb 8 or rc 3.6",
    "- under 20: lmax 2 rc 4.2 cs4 + tail,",
    "  17.1 at ~2.2-2.3 ns (estimate)",
    "- melt data costs +4 to +6 meV/A (red);",
    "  idea A2 (density bound) aims to drop it",
    "- water one layer inside 40 from rc 3.6 + t",
    "",
    "Not in the plot: deployed fast50 students",
    "(SrTiO3 9.9, water 22.9 meV/A at 22-26 ns",
    "on the A100, ~11-13 ns on the B200).",
    "Kernel times only: list rebuilds and",
    "integration never measured on the B200.",
    "Orange positions are estimates; the next",
    "B200 round should time kx3-kx9 and water."]),
    fontsize=9, color=INK2, va="top")

h = [Line2D([], [], color=GREEN, lw=0, marker="^", ms=8, mec=SURF, label="one layer, measured on the B200"),
     Line2D([], [], color=BLUE, lw=2, marker="o", ms=7, mec=SURF, label="two layers, measured (front of measured: solid)"),
     Line2D([], [], color=ORANGE, lw=2, ls=(0, (4, 3)), marker="o", ms=7, mfc=SURF, mec=ORANGE,
            label="round kx, cost estimated from measured parts (bar = range; front incl. these: dashed)"),
     Line2D([], [], color=RED, lw=2, marker="P", ms=8, mfc=SURF, mec=RED, label="trained with melt data (estimated cost)")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Loup-T accuracy vs speed, 3 Dec 2026 afternoon (B200, new 20 / 40 meV/A bars)", x=0.01, y=0.905,
             ha="left", fontsize=13, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(os.path.join(HERE, "pareto_3dec_b.png"), dpi=150, facecolor=SURF)
print("ok")
