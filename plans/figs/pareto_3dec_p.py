"""Loup-T Pareto (6 Dec 2026): Modal ws29a/ws29b on B200, Waves 15-17 + anchors (2-pass mean).
Whole-MD = true 300-step NVE ns/atom-step; exact = force-only. Faint dotted = previous ws27 frontier (B200 pass 1).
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

# (name, valid_F meV/A, exact ns, whole-MD ns) -- ws29a/ws29b B200 2-pass means
STO = [
    ("s21n20", 38.28, 0.923, 1.224),
    ("s30n13", 30.26, 1.800, 2.116),
    ("s32w16", 29.65, 1.926, 2.285),
    ("s22n36", 18.39, 1.796, 2.248),
    ("s32w05", 17.57, 2.314, 2.897),
    ("s32w15", 8.86, 4.964, 5.759),
    ("s31n05", 8.49, 4.719, 5.472),
    ("s12b12", 8.16, 2.848, 3.637),
    ("s32w06", 8.15, 3.236, 4.187),
    ("s32w17", 7.73, 6.024, 6.799),
    ("s31n06", 7.62, 5.657, 6.336),
    ("s32w09", 6.76, 6.537, 7.881),
    ("s31n07", 6.39, 6.131, 7.329),
]
WAT = [
    ("s12b06w", 33.26, 2.176, 3.304),
    ("s28n05w", 33.06, 3.314, 4.385),
    ("s32c02w", 31.17, 2.632, 3.811),
    ("s32w02w", 28.25, 3.775, 5.015),
    ("s29n15w", 27.24, 4.377, 5.609),
    ("s32w14w", 25.72, 5.173, 6.518),
    ("s32w13w", 25.54, 5.636, 7.010),
    ("s32w07w", 25.17, 5.931, 7.362),
    ("s31n16w", 23.71, 6.495, 7.939),
    ("s32w12w", 23.31, 6.108, 7.596),
    ("s29n04w8", 20.46, 7.885, 9.643),
    ("s32w11w", 19.28, 8.321, 10.026),
    ("s32w08w", 18.99, 8.357, 10.154),
    ("s31n19w", 18.76, 9.086, 10.891),
    ("s31n20w", 18.60, 9.641, 11.442),
]

# Previous ws27 B200 whole-MD frontier (valid_F, whole ns)
STO_PREV = [
    (38.28, 1.179), (30.26, 2.079), (28.99, 2.492), (25.17, 2.649),
    (21.87, 2.989), (18.82, 3.350), (18.39, 2.223), (14.64, 3.296),
    (12.31, 3.784), (10.50, 4.353), (10.44, 3.188), (8.16, 3.831), (6.89, 6.426),
]
WAT_PREV = [
    (33.26, 3.486), (33.06, 4.441), (31.90, 4.065), (30.63, 4.402),
    (29.06, 5.331), (28.84, 6.140), (27.87, 5.460), (27.40, 6.324),
    (26.66, 6.658), (25.13, 6.641),
]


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
    lab_off = lab_off or {}
    for nm, e, f, w in rows:
        ax.plot([f, w], [e, e], color=GRAY, lw=0.7, alpha=0.4)
        ax.scatter([f], [e], s=34, facecolors="none", edgecolors=color, alpha=0.6, zorder=5)
        hot = (w, e) in on
        ax.scatter([w], [e], s=70 if hot else 38, color=color if hot else "#bbb", edgecolor=SURF, zorder=7)
        if hot:
            dx, dy = lab_off.get(nm, (5, 4))
            ha = "right" if dx < 0 else "left"
            ax.annotate(f"{nm} {e:.1f} @ {w:.2f}", (w, e), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize=6.6, color=INK)
    if bar:
        ax.axhline(bar, color=RED, ls="--", lw=1.2)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.set_xlabel("B200 ns / atom-step (solid = whole 300-step MD, dashed = exact force)", fontsize=8)
    ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5)
    if log:
        ax.set_yticks([6, 7, 8, 10, 12, 15, 20, 30, 40])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())


STO_OFF = {
    "s21n20": (8, 5),
    "s30n13": (6, 4),
    "s32w16": (6, -9),
    "s22n36": (-6, -8),
    "s32w05": (6, 4),
    "s12b12": (-6, -9),
    "s32w06": (5, 5),
    "s31n06": (-6, -10),
    "s31n07": (6, 4),
}
WAT_OFF = {
    "s12b06w": (6, 4),
    "s32c02w": (6, 4),
    "s32w02w": (6, 4),
    "s29n15w": (6, 4),
    "s32w14w": (4, 7),
    "s32w13w": (-8, -9),
    "s32w07w": (7, -3),
    "s32w12w": (6, 4),
    "s29n04w8": (6, 4),
    "s32w11w": (7, 5),
    "s32w08w": (-8, 5),
    "s31n19w": (6, 3),
    "s31n20w": (-6, -11),
}

fig, (a, b) = plt.subplots(1, 2, figsize=(17, 7), facecolor=SURF)
panel(a, STO, STO_PREV, BLUE, "SrTiO3, B200 (320,000 atoms, 600 K NVE)", True, lab_off=STO_OFF)
panel(b, WAT, WAT_PREV, ORANGE, "Water, B200 (331,776 atoms, 300 K NVE)", False, bar=34.0, lab_off=WAT_OFF)
a.set_xlim(0.7, 9.2)
a.set_ylim(5.6, 44.0)
b.set_xlim(1.8, 13.0)
b.set_ylim(17.3, 35.0)
fig.suptitle("Loup-T Pareto, Modal ws29a/ws29b (Waves 15-17 + anchors, B200 2-pass mean)  -  dotted = ws27 frontier",
             fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(HERE, "pareto_3dec_p.png")
fig.savefig(out, dpi=170)
print("Wrote", out)
