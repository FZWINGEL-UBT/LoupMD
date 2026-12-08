"""Every A100-timed Loup-T student (one layer, B2-S / B2-E / B2-V, their P1 forms, the V16 engine) and the deployed
fast50 students, per system, with the measured Pareto front; trainer-only points of rounds hu-ib at estimated cost.
Data: plans/fast-student-redesign.md (sections 1, 9c, 9d, 9e), collected 2 Dec 2026. Times: ns/atom-step on an A100
(kernel benches at ~330K atoms; fast50 rows are full MD steps). Errors: valid force RMSE, meV/A (recipes and epochs
differ between rounds: the phase-1 screen 150-400 epochs, V16 rounds 600-3,000)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, SURF, GRAY = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb", "#8a8984"
FAM = [  # fixed categorical order
    ("1-layer", "#2a78d6", "o"), ("B2-S", "#eb6834", "o"), ("B2-E", "#1baf7a", "o"), ("B2-S+P1", "#eda100", "D"),
    ("B2-V", "#e87ba4", "o"), ("B2-V+P1", "#6250d6", "D"), ("V16", "#e34948", "o"),
]
COL = {f: (c, m) for f, c, m in FAM}

D = """water,fast50,W0,25.78,22.9
SrTiO3,fast50,S0d,22.47,9.9
water,fast50,W1c,9.22,45.4
water,1-layer,rc3.6,4.32,50.98
water,1-layer,rc4.0,4.83,43.99
water,1-layer,rc4.5,6.33,39.51
SrTiO3,1-layer,rc4.0,8.90,85.66
SrTiO3,1-layer,rc4.6,9.94,53.38
SrTiO3,1-layer,rc4.6 L3,14.53,51.82
water,B2-S,rc3.6,9.32,44.11
water,B2-S,rc4.0,10.78,36.69
water,B2-S,rc4.5,14.75,32.60
SrTiO3,B2-S,rc4.0,14.90,17.40
SrTiO3,B2-S,rc4.6,17.57,12.66
SrTiO3,B2-S,rc4.6 L3,24.18,10.74
water,B2-S,rc4.0 n8,14.36,35.39
water,B2-S,rc4.5 n8,18.24,31.45
SrTiO3,B2-S,rc4.6 n8,20.26,10.66
SrTiO3,B2-S,rc4.6 L3 n8,33.84,9.37
water,B2-E,rc4.0,45.45,33.25
water,B2-E,rc4.5,60.63,29.50
SrTiO3,B2-E,rc4.0,48.58,13.57
SrTiO3,B2-E,rc4.6,54.44,9.53
SrTiO3,B2-E,rc4.6 L3,98.03,8.33
water,B2-S+P1,R16,27.70,31.04
water,B2-S+P1,R32,41.06,30.63
SrTiO3,B2-S+P1,R16,29.81,10.26
SrTiO3,B2-S+P1,R32,41.56,9.91
water,B2-V,rc3.6 Cv4,12.67,37.33
water,B2-V,rc4.0 L1 Cv4,13.59,34.66
water,B2-V,rc4.0 L1 Cv8,16.32,32.79
water,B2-V,rc4.0 Cv4,14.84,30.37
water,B2-V,rc4.0 Cv8,16.69,29.15
water,B2-V,rc4.5 Cv4,19.28,25.84
water,B2-V,rc4.5 Cv8,22.13,24.80
water,B2-V,rc4.5 Cv8 nb4,20.50,28.65
SrTiO3,B2-V,rc4.0 Cv8,20.64,12.80
SrTiO3,B2-V,rc4.6 Cv4,22.94,9.85
SrTiO3,B2-V,rc4.6 Cv8,25.54,9.03
SrTiO3,B2-V,rc4.6 Cv8 nb4,20.02,9.51
SrTiO3,B2-V,rc4.6 Cv4 nb4,16.90,10.6
water,B2-V+P1,Cv4 R16,38.14,23.33
water,B2-V+P1,Cv8 R16,40.30,22.51
SrTiO3,B2-V+P1,Cv8 R16,47.29,7.50
SrTiO3,V16,run 2,10.72,12.39
SrTiO3,V16,C1,9.75,9.00
SrTiO3,V16,c0 2,17.73,8.88
SrTiO3,V16,u3,10.00,7.14
SrTiO3,V16,ks1,10.59,6.39
water,V16,wl1,15.23,25.42
salt,V16,sf8,12.22,9.25
salt,V16,sg5,12.46,8.51
salt,V16,sf1,12.82,8.87
salt,V16,sf4,13.08,8.38
metal,V16,hm1,12.47,71.37
metal,V16,hn1,12.67,58.61
metal,V16,hn3,10.89,59.25
metal,V16,ho1,18.14,55.33"""
PTS = [(s, f, l, float(t), float(e)) for s, f, l, t, e in (r.split(",") for r in D.splitlines())]


def r(base, lo, hi):
    return base * lo, base * hi


EST = {  # trainer-only (rounds hu-ib), cost estimated from a measured base (see pareto_2dec.py)
    "SrTiO3": [("A2", 6.14, *r(10.59, 1.03, 1.08)), ("Cv8 nb8 A2", 5.60, *r(10.59, 1.4 * 1.03, 1.7 * 1.08)),
               ("Cv8 nb8 K8", 5.50, *r(10.59, 1.4 * 1.10, 1.7 * 1.20))],
    "water": [("lmax3 K8", 24.37, *r(15.23 * 1.20, 1.10, 1.20)), ("Cv8 K8", 23.56, *r(15.23 * 1.2 * 1.32, 1.10, 1.20))],
    "salt": [("A2", 7.96, *r(13.08, 1.03, 1.08)), ("K16", 7.69, *r(13.08, 1.15, 1.30))],
    "metal": [("A2", 57.12, *r(12.67, 1.03, 1.08)), ("Cv8nbv8 K16", 53.03, *r(18.14, 1.15, 1.30)),
              ("lmax4 7 paths", 48.84, *r(18.14 * 1.225, 1.10, 1.20))],
}
TITLE = {"SrTiO3": "SrTiO3", "water": "Water", "salt": "Molten salt", "metal": "NbMoTaW metal"}
BAR = {"SrTiO3": 15.0, "water": 34.0}  # owner's bar: +50% of fast50


def front(pts):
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


fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), facecolor=SURF)
for ax, sys_ in zip(axes.flat, ["SrTiO3", "water", "salt", "metal"]):
    ax.set_facecolor(SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6, which="both")
    ax.set_axisbelow(True)
    pts = [p for p in PTS if p[0] == sys_]
    meas = [(t, e) for _, f, _, t, e in pts if f != "fast50"]
    stairs(ax, front(meas), color=INK, lw=1.6, zorder=2)
    for _, f, lab, t, e in pts:
        if f == "fast50":
            ax.scatter([t], [e], s=70, marker="s", color=GRAY, edgecolor=SURF, lw=2, zorder=4)
            ax.annotate(f"fast50 {lab}", (t, e), xytext=(-6, -12) if lab == "W0" else (6, 4), textcoords="offset points",
                        fontsize=7.5, color=INK2, ha="right" if lab == "W0" else "left")
            continue
        c, m = COL[f]
        ax.scatter([t], [e], s=55, marker=m, color=c, edgecolor=SURF, lw=1.5, zorder=4)
        if (t, e) in front(meas) and f == "V16" and lab not in ("u3", "ks1"):
            ax.annotate(lab, (t, e), xytext=(6, -10), textcoords="offset points", fontsize=7.5, color=INK2)
    for lab, e, lo, hi in EST.get(sys_, []):
        mid = (lo + hi) / 2
        ax.plot([lo, hi], [e, e], color=COL["V16"][0], lw=1.6, alpha=0.6, zorder=3)
        ax.scatter([mid], [e], s=55, facecolor=SURF, edgecolor=COL["V16"][0], lw=1.8, zorder=4)
        dy = {"Cv8 nb8 A2": 6, "Cv8 nb8 K8": -10, "Cv8 K8": 6}.get(lab, -3)
        ax.annotate(lab, (hi, e), xytext=(4, dy), textcoords="offset points", fontsize=7, color=INK2)
    if sys_ in BAR:
        ax.axhline(BAR[sys_], color=GRAY, lw=1, ls=(0, (2, 3)), zorder=1)
        ax.annotate("owner's bar (fast50 +50%)", (ax.get_xlim()[0], BAR[sys_]), xytext=(4, 3),
                    textcoords="offset points", fontsize=7, color=INK2)
    if sys_ in ("SrTiO3", "water"):
        ax.set_xscale("log")
        ax.set_xticks([4, 6, 10, 15, 20, 30, 50, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title(TITLE[sys_], loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("A100 ns / atom-step" + (" (log)" if sys_ in ("SrTiO3", "water") else "") + ", lower is faster", fontsize=8.5, color=INK2)
    ax.set_ylabel("valid force RMSE, meV/A", fontsize=8.5, color=INK2)
    if sys_ in ("SrTiO3", "water"):
        ax.set_yscale("log")
        ax.set_yticks([5, 7, 10, 15, 20, 30, 50, 80] if sys_ == "SrTiO3" else [20, 25, 30, 40, 50])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.margins(x=0.08, y=0.1)

h = [Line2D([], [], color=c, lw=0, marker=m, ms=7, mec=SURF, label=f) for f, c, m in FAM]
h += [Line2D([], [], color=GRAY, lw=0, marker="s", ms=7, mec=SURF, label="fast50 (deployed)"),
      Line2D([], [], color=COL["V16"][0], lw=1.6, marker="o", ms=7, mfc=SURF, mec=COL["V16"][0],
             label="V16 + triples, trainer only (cost est.)"),
      Line2D([], [], color=INK, lw=1.6, label="measured Pareto front")]
fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(0.5, 0.997))
fig.suptitle("All Loup-T students on the A100, 30 Nov - 2 Dec 2026", x=0.01, y=0.935, ha="left", fontsize=13, color=INK,
             fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(os.path.join(HERE, "pareto_all_2dec.png"), dpi=150, facecolor=SURF)
print("ok")
