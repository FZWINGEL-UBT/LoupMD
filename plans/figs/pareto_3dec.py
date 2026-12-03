"""Loup-T Pareto fronts, 3 Dec 2026 (data from plans/fast-student-redesign.md: A100 round 8, rounds kk / kl, B200 round f).
One-layer SrTiO3 students now measured as one-layer passes on the A100; a fifth panel has the B200.
Run: mace env python pareto_2dec_c.py (writes the PNG beside this file)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1f9e89", "#8a8984"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
BAR = {"SrTiO3": 15.0, "Water": 34.0}
TARGET_NS = 5.0

# (label, valid F meV/A, A100 ns/atom-step) measured on the V16 engine (Modal A100, 2 Dec)
MEAS = {
    "SrTiO3": [("u3 lmax 2", 7.14, 10.00), ("ks1 lmax 3 (L2 caps)", 6.39, 10.66),
               ("u3r rc2 3.2 (caps + packed rows)", 7.86, 9.17)],
    # water: round iw (1,500 epochs), capped base with G's low halves; packed rows where measured
    "Water": [("wl1 rc 4.5 / 4.4", 25.58, 14.27), ("rc 4.0 / 3.9 (packed)", 30.00, 10.19),
              ("rc 4.0 / 3.6 (packed)", 32.14, 9.50)],
    "Molten salt": [("sf8 rc 6", 9.25, 12.22), ("sg5 rc 6 lmax 3", 8.51, 12.46), ("sf1 rc 6.5", 8.87, 12.82),
                    ("sf4 rc 6.5 lmax 3", 8.38, 13.08)],
    "NbMoTaW metal": [("hm1 lmax 2", 71.37, 12.47), ("hn1 lmax 3", 58.61, 12.67), ("hn3 two-shell L2", 59.25, 10.89),
                      ("ho1 Cv 8 + nbv 8", 55.33, 18.14)],
}
# one-layer students (no layer 2, no A2): A100 kernel time of layers 0 + 1 = total - k2 - k2b (2 Dec, both orders
# within 0.3%); the readout head of a one-layer build is not in it, so these are slight lower bounds. Errors from
# the 600-epoch local screens (rounds is / it).
ONEL = {"SrTiO3": [("1 layer lmax 2 rc 4.6", 15.06, 5.01), ("1 layer lmax 2 rc 5.0", 12.01, 6.52),
                   ("1 layer lmax 3 rc 4.4", 14.76, 6.08), ("1 layer lmax 3 rc 4.6 (2x data)", 12.96, 6.59),
                   ("1 layer lmax 3 rc 4.8", 11.87, 7.64), ("1 layer lmax 3 rc 5.0", 10.14, 8.50)]}
# B200 (Modal, round f build with the packed FFMA2 contraction where measured, else round 2 Dec late), one-layer passes
B200 = [("lmax 2 rc 4.7 (2x data)", 13.68, 2.517), ("lmax 3 rc 4.6 (2x data)", 12.96, 2.805),
        ("lmax 2 rc 5.0", 12.01, 2.917), ("lmax 3 rc 5.0", 10.14, 3.78), ("lmax 2 K3 8 rc 3.3", 34.9, 1.50),
        ("lmax 1, layer 0, rc 3.3", 51.5, 1.09), ("lmax 1, no layer 0, rc 3.3", 132.0, 0.754)]
REF = {"SrTiO3": [("fast50 sto_final", 9.9, 22.47)], "Water": [("fast50 water_zG", 22.9, 25.78)]}


def r(base, lo, hi):
    return base * lo, base * hi


# trainer-only points: (label, valid F, cost low, cost high), cost estimated from the measured base x factors
EST = {
    "SrTiO3": [("K 16", 5.97, *r(10.59, 1.15, 1.30)),
               ("Cv 8 nb 8 K 16 (1,500 ep)", 5.07, *r(10.59, 1.4 * 1.15, 1.7 * 1.30)),
               ("lmax 2 Cv 8 nb 8 K 16", 6.79, *r(10.00, 1.4 * 1.15, 1.7 * 1.30))],
    "Water": [("lmax 3 + K 8", 24.37, *r(15.19 * 1.20, 1.10, 1.20)),
              ("Cv 8 nbv 2 K 16 + A2", 23.83, *r(15.19 * 1.2 * 1.25, 1.18, 1.38)),
              ("Cv 8 K 16 (1,500 ep)", 23.01, *r(15.19 * 1.2 * 1.32, 1.15, 1.30)),
              ("lmax 2 Cv 8 K 16", 24.95, *r(15.19 * 1.32, 1.15, 1.30))],
    "Molten salt": [("A2 aliased", 7.96, *r(13.08, 1.03, 1.08)),
                    ("rc 6 nbv 8 Cv 8 K 16 + A2", 7.16, *r(12.46 * 1.32, 1.18, 1.38))],
    "NbMoTaW metal": [("A2 aliased", 57.12, *r(12.67, 1.03, 1.08)), ("K 8", 56.1, *r(12.67, 1.10, 1.20)),
                      ("rc2 3.6 Cv8 nbv8 A2", 55.42, *r(18.14 * 0.9, 1.03, 1.08)),
                      ("Cv8 nbv8 K 16", 53.03, *r(18.14, 1.15, 1.30)),
                      ("lmax 4, 7 paths", 48.84, *r(18.14 * 1.225, 1.10, 1.20))],
}
# engine on leto (RTX 4000 Ada), A100 = leto / 2.1
LETO = {"SrTiO3": [("A2 engine", 6.14, 24.30 / 2.1), ("A2 rc 4.0", 6.62, 23.73 / 2.1), ("A2 rc2 3.2", 6.55, 23.54 / 2.1)]}

OFF = {("SrTiO3", "A2 engine"): (-8, -13), ("SrTiO3", "A2 rc2 3.2"): (8, -12), ("SrTiO3", "A2 rc 4.0"): (8, 5),
       ("SrTiO3", "ks1 lmax 3 (L2 caps)"): (-8, -10), ("SrTiO3", "u3 lmax 2"): (6, 4),
       ("SrTiO3", "u3r rc2 3.2 (caps + packed rows)"): (-8, 5),
       ("Water", "rc 4.0 / 3.6 (packed)"): (-8, 5), ("Water", "rc 4.0 / 3.9 (packed)"): (6, -8),
       ("SrTiO3", "lmax 2 Cv 8 nb 8 K 16"): (6, 5), ("SrTiO3", "1 layer lmax 2 rc 4.6"): (6, 5), ("SrTiO3", "1 layer lmax 2 rc 5.0"): (-5, -4),
       ("SrTiO3", "1 layer lmax 3 rc 4.4"): (6, -10), ("SrTiO3", "1 layer lmax 3 rc 4.6 (2x data)"): (6, -3),
       ("SrTiO3", "1 layer lmax 3 rc 4.8"): (6, 1), ("SrTiO3", "1 layer lmax 3 rc 5.0"): (6, -3),
       ("NbMoTaW metal", "A2 aliased"): (-6, -12),
       ("NbMoTaW metal", "K 8"): (6, 5), ("Water", "lmax 2 Cv 8 K 16"): (-6, 6)}


def front(pts):
    pts = sorted(pts)
    out, best = [], float("inf")
    for c, e in pts:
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


def ann(ax, sys_, lab, c, e, default):
    off = OFF.get((sys_, lab), default)
    ax.annotate(lab, (c, e), xytext=off, textcoords="offset points", fontsize=7.5, color=INK2,
                ha="right" if off[0] < 0 else "left")


fig, axes = plt.subplots(2, 3, figsize=(17, 8.6), facecolor=SURF)
panels = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
for ax, sys_ in zip(panels, MEAS):
    style(ax)
    m, est, lt, ol = MEAS[sys_], EST[sys_], LETO.get(sys_, []), ONEL.get(sys_, [])
    meas_pts = [(c, e) for _, e, c in m + lt]
    stairs(ax, front(meas_pts), color=BLUE, lw=2, zorder=2)
    stairs(ax, front(meas_pts + [(c, e) for _, e, c in ol] + [((lo + hi) / 2, e) for _, e, lo, hi in est]),
           color=ORANGE, lw=2, ls=(0, (4, 3)), zorder=2)
    ax.scatter([c for _, _, c in m], [e for _, e, _ in m], s=60, color=BLUE, edgecolor=SURF, lw=2, zorder=4)
    for lab, e, c in m:
        ann(ax, sys_, lab, c, e, (6, 4))
    if lt:
        ax.scatter([c for _, _, c in lt], [e for _, e, _ in lt], s=64, marker="D", facecolor=SURF, edgecolor=BLUE,
                   lw=2, zorder=4)
    for lab, e, c in lt:
        ann(ax, sys_, lab, c, e, (6, 4))
    if ol:
        ax.scatter([c for _, _, c in ol], [e for _, e, _ in ol], s=70, marker="^", color=GREEN, edgecolor=SURF,
                   lw=2, zorder=5)
    for lab, e, c in ol:
        ann(ax, sys_, lab, c, e, (6, 4))
    for lab, e, lo, hi in est:
        ax.plot([lo, hi], [e, e], color=ORANGE, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([(lo + hi) / 2], [e], s=60, facecolor=SURF, edgecolor=ORANGE, lw=2, zorder=4)
        ann(ax, sys_, lab, (lo + hi) / 2, e, (6, -11))
    for lab, e, c in REF.get(sys_, []):
        ax.scatter([c], [e], s=60, marker="s", color=GRAY, edgecolor=SURF, lw=2, zorder=4)
        ax.annotate(lab, (c, e), xytext=(-6, 6), textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
    ax.axvline(TARGET_NS, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.annotate("5 ns target", (TARGET_NS, 1), xycoords=("data", "axes fraction"), xytext=(4, -10),
                textcoords="offset points", fontsize=7.5, color=INK2)
    if sys_ in BAR:
        ax.axhline(BAR[sys_], color=INK2, lw=1, ls=(0, (6, 3)), zorder=1)
        ax.annotate(f"bar {BAR[sys_]:g}", (1, BAR[sys_]), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                    textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
    ax.set_title(sys_, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("A100 ns / atom-step (lower is faster)", fontsize=8.5, color=INK2)
    ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5, color=INK2)
    ax.margins(x=0.12, y=0.12)
    lo_x, hi_x = ax.get_xlim()
    ax.set_xlim(min(lo_x, TARGET_NS - 0.8), hi_x)

BOFF = {"lmax 2 rc 4.7 (2x data)": (-6, 6), "lmax 3 rc 4.6 (2x data)": (6, 6), "lmax 2 rc 5.0": (6, -11),
        "lmax 1, no layer 0, rc 3.3": (8, -4)}
# fifth panel: SrTiO3 one-layer passes on the B200 (log error axis: the sub-ns demonstration shapes are far off the bar)
ax = axes[0, 2]
style(ax)
ax.set_yscale("log")
stairs(ax, front([(c, e) for _, e, c in B200]), color=GREEN, lw=2, zorder=2)
ax.scatter([c for _, _, c in B200], [e for _, e, _ in B200], s=70, marker="^", color=GREEN, edgecolor=SURF, lw=2, zorder=5)
for lab, e, c in B200:
    ax.annotate(lab, (c, e), xytext=BOFF.get(lab, (6, 3)), textcoords="offset points", fontsize=7.5, color=INK2,
                ha="right" if BOFF.get(lab, (6, 3))[0] < 0 else "left")
ax.axhline(BAR["SrTiO3"], color=INK2, lw=1, ls=(0, (6, 3)), zorder=1)
ax.annotate("bar 15", (1, BAR["SrTiO3"]), xycoords=("axes fraction", "data"), xytext=(-4, 3), textcoords="offset points",
            fontsize=7.5, color=INK2, ha="right")
ax.axvline(1.0, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
ax.annotate("1 ns", (1.0, 0), xycoords=("data", "axes fraction"), xytext=(4, 4), textcoords="offset points",
            fontsize=7.5, color=INK2)
ax.set_xlim(0.4, 4.6)
ax.set_yticks([10, 15, 20, 30, 50, 100])
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_title("SrTiO3 one layer on the B200", loc="left", fontsize=11, color=INK, fontweight="bold")
ax.set_xlabel("B200 ns / atom-step (lower is faster)", fontsize=8.5, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A (log)", fontsize=8.5, color=INK2)
axes[1, 2].axis("off")
axes[1, 2].text(0.02, 0.95, "\n".join([
    "Since 2 Dec evening:",
    "- one layer measured on the A100 (round 8): lmax 2 rc 4.6",
    "  5.01 ns at 15.06 meV/A, 0.06 above the bar",
    "- 2x training data: valid F -0.4 to -0.6 meV/A, MD onset no better",
    "  (lmax 2 rc 4.7: 3,314 -> 2,802 K, mean of 3 seeds)",
    "- hot 900 / 1,500 K frames: 14.6 meV/A, onset 2,398 K",
    "- B200: packed FFMA2 contraction -2 to -5.5% (round f);",
    "  round g (atomics / fetch / k1 registers) running",
    "- water one layer inside the bar only at rc 5.5 (33.7)",
    "  and rc 6.0 (32.3): not yet timed, not plotted"]),
    fontsize=9, color=INK2, va="top", family="sans-serif")

h = [Line2D([], [], color=BLUE, lw=2, marker="o", ms=7, mec=SURF, label="measured on the engine (Pareto front solid)"),
     Line2D([], [], color=BLUE, lw=0, marker="D", ms=7, mfc=SURF, mec=BLUE, mew=2, label="engine on leto, A100 = leto / 2.1"),
     Line2D([], [], color=GREEN, lw=0, marker="^", ms=8, mec=SURF,
            label="one layer, measured one-layer pass (A100 round 8; B200 panel: B200)"),
     Line2D([], [], color=ORANGE, lw=2, ls=(0, (4, 3)), marker="o", ms=7, mfc=SURF, mec=ORANGE,
            label="trainer only, cost estimated (bar = range; front dashed incl. one layer)"),
     Line2D([], [], color=GRAY, lw=0, marker="s", ms=7, mec=SURF, label="deployed fast50 student")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Loup-T accuracy vs speed, 3 Dec 2026 (one-layer students measured on the A100 and the B200)", x=0.01,
             y=0.905, ha="left", fontsize=13, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(os.path.join(HERE, "pareto_3dec.png"), dpi=150, facecolor=SURF)
print("ok")
