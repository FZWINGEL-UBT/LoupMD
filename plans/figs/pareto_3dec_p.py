"""Loup-T Pareto (5 Dec 2026): Modal ws27 on B200, LOUPT_WS V33b, Wave 8-14 checkpoints.
Whole-MD = true 300-step NVE ns/atom-step; exact = force-only. B200 pass 1 only (the run hit the 720 s timeout
before pass 2; earlier rounds showed <= 0.3% pass-to-pass drift). Faint dotted = previous frontier (ws23-ws25).
Run: python plans/figs/pareto_3dec_p.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
INK, GRAY, GRID, SURF = "#0b0b0b", "#8e8d87", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE, GREEN, RED = "#1d6fd0", "#ea6526", "#16967f", "#c23b22"

# (name, valid_F meV/A, exact ns, whole-MD ns)  -- ws27 B200 pass 1
STO = [
    ("s21n20", 38.28, 0.853, 1.179), ("s14n13", 37.43, 0.916, 1.220), ("s30n13", 30.26, 1.739, 2.079),
    ("s29n17", 28.99, 2.084, 2.492), ("s29n16", 25.17, 2.143, 2.649), ("s30n14", 22.60, 2.975, 3.478),
    ("s29n08", 21.87, 2.487, 2.989), ("s29n09", 18.82, 2.751, 3.350), ("s22n36", 18.39, 1.758, 2.223),
    ("s27n13", 17.02, 3.248, 3.699), ("s29n10", 15.72, 2.988, 3.622), ("s28n17", 14.64, 2.676, 3.296),
    ("s29n18", 12.31, 3.157, 3.784), ("s28n18", 10.50, 3.588, 4.353), ("s14n12", 10.44, 2.685, 3.188),
    ("s29n11", 8.31, 4.755, 5.425), ("s12b12", 8.16, 3.038, 3.831), ("s29n12", 6.89, 5.233, 6.426),
]
WAT = [
    ("s12b06w", 33.26, 2.322, 3.486), ("s23n05w", 33.22, 2.414, 3.439), ("s28n05w", 33.06, 3.371, 4.441), ("s30n07w", 31.90, 3.021, 4.065),
    ("s30n05w", 30.63, 3.364, 4.402), ("s30n01w", 30.56, 3.377, 4.431), ("s28n09w", 29.06, 4.191, 5.331),
    ("s30n02w", 28.84, 4.993, 6.140), ("s27n08w", 27.87, 4.224, 5.460), ("s30n11w", 27.40, 4.875, 6.324),
    ("s29n15w", 27.24, 4.420, 5.650), ("s30n08w", 26.66, 5.503, 6.658), ("s29n06w4", 25.13, 5.288, 6.641),
]
# previous frontier, ws25 B200 whole-MD (valid_F, whole ns)
STO_PREV = [(38.28, 1.114), (37.43, 1.154), (28.06, 1.634), (18.39, 2.087), (10.44, 2.702), (8.16, 3.348), (7.44, 3.838)]
WAT_PREV = [(33.26, 3.192), (32.48, 3.422), (31.60, 3.552), (30.81, 4.086), (29.30, 4.188), (27.36, 4.746), (25.90, 6.041)]


def front(pts):  # pts: (cost, err)
    out, best = [], float("inf")
    for c, e in sorted(pts):
        if e < best:
            out.append((c, e)); best = e
    return out


def stairs(ax, fr, **kw):
    xs, ys = [], []
    for i, (c, e) in enumerate(fr):
        if i:
            xs.append(c); ys.append(fr[i - 1][1])
        xs.append(c); ys.append(e)
    ax.plot(xs, ys, **kw)


def panel(ax, rows, prev, color, title, log, bar=None, lab_off=None):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    if log:
        ax.set_yscale("log")
    stairs(ax, front([(w, e) for w, e in [(p[1], p[0]) for p in prev]]), color="#c8bfb4", lw=1.8, ls=":", zorder=2)
    stairs(ax, front([(f, e) for _, e, f, _ in rows]), color=GRAY, lw=1.3, ls="--", zorder=3)
    fw = front([(w, e) for _, e, _, w in rows])
    stairs(ax, fw, color=INK, lw=2.4, zorder=4)
    on = {(w, e) for w, e in fw}
    for nm, e, f, w in rows:
        ax.plot([f, w], [e, e], color=GRAY, lw=0.7, alpha=0.4)
        ax.scatter([f], [e], s=34, facecolors="none", edgecolors=color, alpha=0.6, zorder=5)
        hot = (w, e) in on
        ax.scatter([w], [e], s=70 if hot else 38, color=color if hot else "#bbb", edgecolor=SURF, zorder=7)
        if hot:
            ax.annotate(f"{nm} {e:.1f} @ {w:.2f}", (w, e), xytext=(5, 4), textcoords="offset points",
                        fontsize=6.6, color=INK)
    if bar:
        ax.axhline(bar, color=RED, ls="--", lw=1.2)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.set_xlabel("B200 ns / atom-step (solid = whole 300-step MD, dashed = exact force)", fontsize=8)
    ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5)
    if log:
        ax.set_yticks([7, 8, 10, 12, 15, 20, 30, 40])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())


fig, (a, b) = plt.subplots(1, 2, figsize=(17, 7), facecolor=SURF)
panel(a, STO, STO_PREV, BLUE, "SrTiO3, B200 (320,000 atoms, 600 K NVE)", True)
panel(b, WAT, WAT_PREV, ORANGE, "Water, B200 (331,776 atoms, 300 K NVE)", False, bar=34.0)
b.set_ylim(24.5, 34.5)
fig.suptitle("Loup-T Pareto, Modal ws27 (LOUPT_WS V33b, Wave 8-14; B200 pass 1 only)  -  dotted = ws25 frontier",
             fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(HERE, "pareto_3dec_p.png")
fig.savefig(out, dpi=170)
print("Wrote", out)
