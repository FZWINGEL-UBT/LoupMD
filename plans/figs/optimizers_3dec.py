"""Adam vs Muon vs SOAP on one model: Loup-S student s64l0 (width 64, rc 5.0) distilled from MACE-MH-1 (omat_pbe) on
SrTiO3, 300 training / 30 validation frames, batch 4, 60 epochs, same loss weights (energy x1000 from epoch 51).
Data: ~/loup-train/<run>/work/results/recipe_log.jsonl (validation after every epoch, EMA model; 24-26 Nov runs).
Column 1: one identical recipe (peak lr 0.03) for all three. Columns 2-3: each optimiser's best batch-4 60-epoch recipe
(Adam peak 0.05; Muon momentum 0.99 and SOAP blocked + cautious Adam, both peak 0.08); thin lines = seeds, thick = median.
Run in WSL: python3 optimizers_3dec.py (needs matplotlib; writes the PNG beside this file)."""
import json, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/loup-train")
COL = {"Adam": "#8a8984", "Muon": "#2a78d6", "SOAP": "#eb6834"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

SAME = {"Adam": ["fast-r-r30-60-clip1", "fast-r-r30-60-clip1-s2", "fast-r-r30-60-clip1-s3"],
        "Muon": ["fast-r-f60-p3"], "SOAP": ["fast-r-f60-soap"]}
BEST = {"Adam": ["fast-r-r50-60-clip1", "fast-r-r50-60-clip1-s2", "fast-r-r50-60-clip1-s3"],
        "Muon": ["fast-r-e52-60-base-s1", "fast-r-e52-60-base-s2", "fast-r-e52-60-base-s3"],
        "SOAP": ["fast-r-f60-lsbk-s1", "fast-r-f60-lsbk-s2", "fast-r-f60-lsbk-s3"]}


def load(run):
    rows = [json.loads(l) for l in open(f"{ROOT}/{run}/work/results/recipe_log.jsonl") if l.strip()]
    ep = [r for r in rows[1:] if "valid" in r]
    v = [r["valid"]["Default"] for r in ep]
    return ([r["epoch"] + 1 for r in ep], [x["rmse_f"] for x in v], [x["loss"] for x in v], [r["train_s"] for r in ep])


def style(ax, ylab, xlab="epoch"):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6, which="both")
    ax.set_axisbelow(True)
    ax.set_yscale("log")
    if "RMSE" in ylab:
        ax.set_yticks([5, 6, 8, 10, 15, 20, 30, 50])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(ylab, fontsize=8.5, color=INK2)
    ax.set_xlabel(xlab, fontsize=8.5, color=INK2)


def draw(ax, runs, idx, xidx=0, label_end=True):
    for opt, names in runs.items():
        data = [load(n) for n in names]
        for d in data:
            ax.plot(d[xidx], d[idx], color=COL[opt], lw=0.8, alpha=0.45)
        n = min(len(d[0]) for d in data)
        x = [statistics.median(d[xidx][i] for d in data) for i in range(n)]
        y = [statistics.median(d[idx][i] for d in data) for i in range(n)]
        ax.plot(x, y, color=COL[opt], lw=2.2)
        if label_end:
            fin = sorted(d[idx][-1] for d in data)
            txt = " / ".join(f"{v:.2f}" for v in fin) if idx == 1 else f"{y[-1]:.1e}"
            dy = {"Muon": 6, "SOAP": -6}.get(opt, 0)
            ax.annotate(f"{opt} {txt}", (x[-1], y[-1]), xytext=(5, dy), textcoords="offset points", fontsize=7.5,
                        color=COL[opt], va="center")


def mark_switch(ax):
    ax.axvline(51, color=INK2, lw=0.8, ls=(0, (2, 3)))
    ax.annotate("energy weight x1000", (51, 1), xycoords=("data", "axes fraction"), xytext=(-3, -10),
                textcoords="offset points", fontsize=7, color=INK2, ha="right")


fig, axes = plt.subplots(2, 3, figsize=(17, 9), facecolor=SURF)
for col, runs, title in ((0, SAME, "Same recipe for all three (peak lr 0.03)"),
                         (1, BEST, "Each optimiser's best 60-epoch recipe")):
    ax = axes[0, col]
    style(ax, "validation force RMSE, meV/A (log)")
    draw(ax, runs, 1)
    mark_switch(ax)
    ax.set_xlim(0, 72)
    ax.set_ylim(4.5, 60)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax = axes[1, col]
    style(ax, "validation loss (log)")
    draw(ax, runs, 2)
    mark_switch(ax)
    ax.set_xlim(0, 72)

ax = axes[0, 2]
style(ax, "validation force RMSE, meV/A (log)", "seconds of training steps (5060 Ti)")
draw(ax, BEST, 1, xidx=3)
ax.set_ylim(4.5, 60)
ax.set_title("Best recipes against training time", loc="left", fontsize=11, color=INK, fontweight="bold")

axes[1, 2].axis("off")
axes[1, 2].text(0.0, 0.97, "\n".join([
    "Model: Loup-S student s64l0 (MACE, width 64, rc 5.0),",
    "distilled from MACE-MH-1 omat_pbe on SrTiO3;",
    "300 train / 30 valid frames, batch 4, 60 epochs,",
    "validation of the EMA model after every epoch.",
    "",
    "Adam: AMSGrad on every parameter, clip 1.",
    "Muon / SOAP: on the 27 matrix blocks; Adam on the",
    "embedding, readouts and contraction weights.",
    "",
    "Left: one schedule (peak 0.03) for all; Adam 3 seeds,",
    "Muon and SOAP one each (SOAP was the torch",
    "reference, hence slow; not used for timing).",
    "Middle / right: Adam peak 0.05; Muon momentum 0.99",
    "and SOAP blocked + cautious Adam, both peak 0.08.",
    "3 seeds each; thin = seeds, thick = median;",
    "end labels = final value of each seed.",
    "",
    "Dotted line: training switches to energy weight 1000",
    "(the validation loss shown is not visibly affected).",
    "Later SOAP recipes (tuned betas, batch 1) reach",
    "4.2-4.5 meV/A: OPTIMISER_NOTES.md."]),
    fontsize=9, color=INK2, va="top")

h = [Line2D([], [], color=COL[k], lw=2.2, label=k) for k in COL]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=10, labelcolor=INK2,
           bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Adam vs Muon vs SOAP on one model (Loup-S s64l0, SrTiO3, batch 4, 60 epochs)", x=0.01, y=0.94,
             ha="left", fontsize=13, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(HERE, "optimizers_3dec.png"), dpi=150, facecolor=SURF)
print("ok")
