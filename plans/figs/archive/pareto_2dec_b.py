"""Loup-T Pareto fronts and the metal's lever history, 2 Dec 2026 (data from plans/fast-student-redesign.md 9e).
Run: mace env python pareto_2dec.py (writes the PNGs beside this file)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

# (label, valid F meV/A, A100 ns/atom-step) measured on the V16 engine (Modal A100, 2 Dec, k3-capped build where run)
MEAS = {
    "SrTiO3": [("u3 lmax 2", 7.14, 10.00), ("ks1 lmax 3", 6.39, 10.59)],
    "Water": [("wl1 lmax 2", 25.42, 15.19)],
    "Molten salt": [("sf8 rc 6", 9.25, 12.22), ("sg5 rc 6 lmax 3", 8.51, 12.46), ("sf1 rc 6.5", 8.87, 12.82),
                    ("sf4 rc 6.5 lmax 3", 8.38, 13.08)],
    "NbMoTaW metal": [("hm1 lmax 2", 71.37, 12.47), ("hn1 lmax 3", 58.61, 12.67), ("hn3 two-shell L2", 59.25, 10.89),
                      ("ho1 Cv 8 + nbv 8", 55.33, 18.14)],
}
# deployed fast50 students (FastLR-SK, older engine), for reference
REF = {"SrTiO3": [("fast50 sto_final", 9.9, 22.47)], "Water": [("fast50 water_zG", 22.9, 25.78)]}
# trainer-only points: (label, valid F, cost low, cost high) -- cost ESTIMATED from the measured base x factors:
# aliased triples x1.03-1.08, new-column triples x1.10-1.20 (K 16 x1.15-1.30), lmax 4 x1.20-1.25, water lmax 3 x1.20,
# Cv 8 x1.32 (water) / x1.4-1.7 with nb 8 (SrTiO3)
def r(base, lo, hi):
    return base * lo, base * hi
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
# engine on leto (RTX 4000 Ada, p43, 40,000 atoms, mean of both orders), A100 = leto / 2.1 (the measured ratio)
LETO = {"SrTiO3": [("u3r lmax 2 rc2 3.2", 7.86, 17.14 / 2.1), ("A2 engine", 6.14, 24.30 / 2.1),
                   ("A2 rc 4.0", 6.62, 23.73 / 2.1), ("A2 rc2 3.2", 6.55, 23.54 / 2.1)]}


OFF = {("SrTiO3", "A2 engine"): (-8, -13), ("SrTiO3", "A2 rc2 3.2"): (8, -12), ("SrTiO3", "A2 rc 4.0"): (8, 5),
       ("SrTiO3", "ks1 lmax 3"): (-8, -4), ("SrTiO3", "u3 lmax 2"): (6, 4),
       ("SrTiO3", "lmax 2 Cv 8 nb 8 K 16"): (6, 5), ("NbMoTaW metal", "A2 aliased"): (-6, -12),
       ("NbMoTaW metal", "K 8"): (6, 5), ("Water", "lmax 2 Cv 8 K 16"): (-6, 6)}


def front(pts):
    """Pareto staircase (lower error, lower cost) of (cost, err) points."""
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


fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), facecolor=SURF)
for ax, sys_ in zip(axes.flat, MEAS):
    style(ax)
    m = MEAS[sys_]
    est = EST[sys_]
    lt = LETO.get(sys_, [])
    stairs(ax, front([(c, e) for _, e, c in m + lt]), color=BLUE, lw=2, zorder=2)
    stairs(ax, front([(c, e) for _, e, c in m + lt] + [((lo + hi) / 2, e) for _, e, lo, hi in est]),
           color=ORANGE, lw=2, ls=(0, (4, 3)), zorder=2)
    ax.scatter([c for _, _, c in m], [e for _, e, _ in m], s=60, color=BLUE, edgecolor=SURF, lw=2, zorder=4)
    for lab, e, c in m:
        off = OFF.get((sys_, lab), (6, 4))
        ax.annotate(lab, (c, e), xytext=off, textcoords="offset points", fontsize=7.5, color=INK2,
                    ha="right" if off[0] < 0 else "left")
    if lt:
        ax.scatter([c for _, _, c in lt], [e for _, e, _ in lt], s=64, marker="D", facecolor=SURF, edgecolor=BLUE, lw=2,
                   zorder=4)
    for lab, e, c in lt:
        off = OFF.get((sys_, lab), (6, 4))
        ax.annotate(lab, (c, e), xytext=off, textcoords="offset points", fontsize=7.5, color=INK2,
                    ha="right" if off[0] < 0 else "left")
    for lab, e, lo, hi in est:
        ax.plot([lo, hi], [e, e], color=ORANGE, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([(lo + hi) / 2], [e], s=60, facecolor=SURF, edgecolor=ORANGE, lw=2, zorder=4)
        off = OFF.get((sys_, lab), (6, -11))
        ax.annotate(lab, ((lo + hi) / 2, e), xytext=off, textcoords="offset points", fontsize=7.5, color=INK2,
                    ha="right" if off[0] < 0 else "left")
    for lab, e, c in REF.get(sys_, []):
        ax.scatter([c], [e], s=60, marker="s", color=GRAY, edgecolor=SURF, lw=2, zorder=4)
        ax.annotate(lab, (c, e), xytext=(-6, 6), textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
    ax.set_title(sys_, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("A100 ns / atom-step (lower is faster)", fontsize=8.5, color=INK2)
    ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5, color=INK2)
    ax.margins(x=0.12, y=0.12)

from matplotlib.lines import Line2D
h = [Line2D([], [], color=BLUE, lw=2, marker="o", ms=7, mec=SURF, label="measured on the engine (Pareto front solid)"),
     Line2D([], [], color=BLUE, lw=0, marker="D", ms=7, mfc=SURF, mec=BLUE, mew=2,
            label="engine on leto, A100 = leto / 2.1"),
     Line2D([], [], color=ORANGE, lw=2, ls=(0, (4, 3)), marker="o", ms=7, mfc=SURF, mec=ORANGE,
            label="trainer only, cost estimated (bar = range; front dashed)"),
     Line2D([], [], color=GRAY, lw=0, marker="s", ms=7, mec=SURF, label="deployed fast50 student")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Loup-T accuracy vs speed, 2 Dec 2026 (evening; 40K-atom timings, ~6-15% optimistic for large cells)", x=0.01, y=0.935, ha="left", fontsize=13, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(os.path.join(HERE, "pareto_2dec_b.png"), dpi=150, facecolor=SURF)

# Metal: what moved its error (720 frames unless noted, valid F)
steps = [("lmax 2", 71.37), ("lmax 3", 58.61), ("+ Cv 8 nbv 8", 55.33), ("lmax 4", 52.98),
         ("+ 5 triples K 8", 49.5), ("+ all 7 triples", 48.84), ("SOAP-Muon\n(hr2 base)", None)]
fig2, ax = plt.subplots(figsize=(9, 4.4), facecolor=SURF)
style(ax)
vals = [v for _, v in steps if v is not None]
labs = [l for l, v in steps if v is not None]
ax.bar(range(len(vals)), vals, width=0.6, color=BLUE, edgecolor=SURF, lw=2, zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(len(vals)), labs, fontsize=8.5, color=INK2)
ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5, color=INK2)
ax.set_ylim(0, 80)
ax.set_title("NbMoTaW metal: each lever's step (cumulative, 720 frames)", loc="left", fontsize=11, color=INK,
             fontweight="bold")
ax.text(len(vals) - 1, 70, "-32% from lmax 2;\nthe last three steps run\nin the trainer only", ha="right", fontsize=8,
        color=INK2)
fig2.tight_layout()
fig2.savefig(os.path.join(HERE, "metal_levers_2dec_b.png"), dpi=150, facecolor=SURF)
print("ok")
