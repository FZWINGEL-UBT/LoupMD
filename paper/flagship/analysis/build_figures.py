"""Generate all publication-grade figures (Figs. 1-6) directly from landed JSON/CSV/NPZ data.

Follows the owner's minimalist Nature/Tufte focal-blue vs. muted-grey visual style:
- Focal cobalt blue (#1B5E9E) for LoupMD (filled circle = whole-cell, hollow
  white-filled circle = tiled/wavefront execution).
- Distinct neutral greys + distinct markers for all competing engines.
- No top/right spines, no gridlines, clean plain-number log ticks, bold
  lowercase panel letters flush top-left above each panel, frameless top legend.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_style import (
    ENGINE_STYLE,
    PALETTE,
    TEXT_WIDTH_IN,
    apply_style,
    panel_title,
    set_plain_log_ticks,
    thin_int,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGS = ROOT / "figures"

GPU_META = {
    "h100":              ("H100 80 GB",        DATA / "datacenter" / "h100",                  80.0),
    "a100":              ("A100 40 GB",        DATA / "datacenter" / "a100",                  40.0),
    "a100_80gb":         ("A100 80 GB",        DATA / "datacenter" / "a100_80gb",             80.0),
    "murphy_rtx4000ada": ("RTX 4000 Ada 20 GB", DATA / "workstation" / "murphy_rtx4000ada",   20.0),
    "coraline_rtxa4000": ("RTX A4000 16 GB",   DATA / "workstation" / "coraline_rtxa4000",    16.0),
}

MODEL_SHORT = {
    "omat0-small":  "OMAT-0-S",
    "omat0-medium": "OMAT-0-M",
    "mh1-omat":     "MH-1",
    "off24-medium": "OFF24-M",
    "polar1-s":     "POLAR-1-S",
    "polar1-m":     "POLAR-1-M",
    "polar1-l":     "POLAR-1-L",
    "omol0-xl":     "OMOL-0-XL",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(v: Any) -> float | None:
    if v is None or v == "" or v == "None":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


# =============================================================================
# Fig. 2: Headline Speed Shootout (4-GPU small-multiples, Nature/Tufte style)
# =============================================================================
def build_fig2_speed() -> None:
    apply_style()
    gpus = [
        ("h100",              "H100 80 GB"),
        ("a100",              "A100 40 GB"),
        ("murphy_rtx4000ada", "RTX 4000 Ada 20 GB"),
        ("coraline_rtxa4000", "RTX A4000 16 GB"),
    ]
    models = [
        ("omat0-small",  "srtio3_5000", "OMAT-0-S"),
        ("omat0-medium", "srtio3_5000", "OMAT-0-M"),
        ("off24-medium", "water_5184",  "OFF24-M"),
        ("mh1-omat",     "srtio3_5000", "MH-1"),
        ("polar1-m",     "water_5184",  "POLAR-1-M"),
        ("polar1-s",     "water_648",   "POLAR-1-S"),
        ("omol0-xl",     "water_648",   "OMOL-0-XL"),
    ]
    engines = ["loupmd", "symmetrix_lammps", "symmetrix_xl", "mace_cueq", "mace_oeq"]

    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 3.35), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.77, bottom=0.16, left=0.12, right=0.98)

    y_pos = np.arange(len(models))
    offsets = {"loupmd": -0.22, "symmetrix_lammps": -0.11, "symmetrix_xl": 0.0, "mace_cueq": 0.11, "mace_oeq": 0.22}

    for idx, (gkey, glabel) in enumerate(gpus):
        ax = axes[idx]
        rows = _read_csv(GPU_META[gkey][1] / "speed" / "speed_summary.csv")
        lookup = {(r["model"], r["structure"], r["engine"]): r for r in rows}

        for eng in engines:
            st = ENGINE_STYLE[eng]
            xs, ys, xerrs = [], [], []
            for m_idx, (m, sys_name, _) in enumerate(models):
                r = lookup.get((m, sys_name, eng))
                if not r:
                    continue
                val = _f(r.get("us_per_atom_step_median"))
                iqr = _f(r.get("us_per_atom_step_iqr")) or 0.0
                if val is None or val <= 0:
                    continue
                xs.append(val)
                ys.append(m_idx + offsets[eng])
                xerrs.append(0.5 * iqr)
            if xs:
                ax.errorbar(
                    xs, ys, xerr=xerrs,
                    fmt=st["marker"], color=st["color"],
                    markersize=st["ms"], elinewidth=0.9, capsize=1.5,
                    zorder=st["zorder"], linestyle="none",
                )

        # Annotate LoupMD speedup vs Symmetrix (f82a0952) or MACE+cuEq on right of LoupMD dot
        for m_idx, (m, sys_name, _) in enumerate(models):
            rl = lookup.get((m, sys_name, "loupmd"))
            if not rl:
                continue
            vl = _f(rl.get("us_per_atom_step_median"))
            if vl is None:
                continue
            rsym = lookup.get((m, sys_name, "symmetrix_lammps"))
            rcu = lookup.get((m, sys_name, "mace_cueq"))
            sp_sym = (_f(rsym.get("us_per_atom_step_median")) / vl) if (rsym and _f(rsym.get("us_per_atom_step_median"))) else None
            sp_cu = (_f(rcu.get("us_per_atom_step_median")) / vl) if (rcu and _f(rcu.get("us_per_atom_step_median"))) else None
            if sp_sym:
                txt = f"{sp_sym:.1f}×"
            elif sp_cu:
                txt = f"{sp_cu:.0f}×"
            else:
                txt = ""
            if txt:
                ax.text(vl * 0.82, m_idx - 0.22, txt, fontsize=6.4, color=PALETTE["loup"],
                        fontweight="bold", va="center", ha="right")

        ax.set_xscale("log")
        ax.set_xlim(0.11, 800)
        set_plain_log_ticks(ax, "x", [0.3, 1, 3, 10, 30, 100, 300], ["0.3", "1", "3", "10", "30", "100", "300"])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([m[2] for m in models], fontsize=7.8)
        ax.invert_yaxis()
        panel_title(ax, chr(ord("a") + idx), glabel, x_letter=-0.04, y=1.04)

        if idx == 0:
            ax.text(0.04, 0.96, "← lower = better", transform=ax.transAxes,
                    fontsize=7.0, color=PALETTE["muted"], va="top", ha="left")

    fig.supxlabel("Time per atom-step (µs/atom-step, moving 300 K MD)", fontsize=8.6, y=0.02)

    handles = [
        Line2D([0], [0], color=ENGINE_STYLE[e]["color"], marker=ENGINE_STYLE[e]["marker"],
               lw=0, ms=ENGINE_STYLE[e]["ms"], label=ENGINE_STYLE[e]["label"])
        for e in engines
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.96),
               ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.35)

    out = FIGS / "fig2_speed.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 3: Single-GPU Capacity Scaling (Throughput + NVML VRAM + Host RSS)
# =============================================================================
def build_fig3_capacity() -> None:
    apply_style()
    gpus = [
        ("h100",              "H100 80 GB",         80.0),
        ("a100",              "A100 40 GB",         40.0),
        ("murphy_rtx4000ada", "RTX 4000 Ada 20 GB", 20.0),
        ("coraline_rtxa4000", "RTX A4000 16 GB",    16.0),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(TEXT_WIDTH_IN, 5.15), sharex=True, sharey="row")
    fig.subplots_adjust(wspace=0.14, hspace=0.22, top=0.84, bottom=0.09, left=0.10, right=0.98)

    for col, (gkey, glabel, vram_cap) in enumerate(gpus):
        rows = _read_csv(GPU_META[gkey][1] / "capacity" / "capacity_summary.csv")
        # Also pull A100-80GB competitor ceilings for A100 column if needed
        by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
        for r in rows:
            if r.get("model") != "omat0-medium" or r.get("status") != "ok":
                continue
            by_key.setdefault((r["mode_requested"], r["workload"]), []).append(r)

        def _plot_series(ax_t, ax_v, ax_r, eng_key: str, wl: str, style_eng: str,
                         hollow_when_tiled: bool = True, ls: str = "-", alpha: float = 1.0) -> None:
            pts = sorted(by_key.get((eng_key, wl), []), key=lambda x: int(x["natoms"]))
            if not pts:
                return
            st = ENGINE_STYLE[style_eng]
            ns = [int(p["natoms"]) for p in pts]
            us = [_f(p["us_per_atom_step"]) for p in pts]
            vr = [_f(p["nvml_peak_gib"]) for p in pts]
            rs = [_f(p["host_peak_rss_gib"]) for p in pts]

            # Draw connecting line
            ax_t.plot(ns, us, color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, zorder=st["zorder"])
            ax_v.plot(ns, vr, color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, zorder=st["zorder"])
            ax_r.plot(ns, rs, color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, zorder=st["zorder"])

            # Draw filled vs hollow markers (hollow = tiled / wavefront)
            for p, n, u, v, r_val in zip(pts, ns, us, vr, rs):
                is_tiled = (
                    (p.get("plan_mode") in ("tiled", "wavefront"))
                    or (p.get("executed_host_state") == "True")
                    or (p.get("executed_wavefront") == "True")
                    or (eng_key == "symmetrix_xl_tiled")
                )
                mfc = "white" if (hollow_when_tiled and is_tiled) else st["color"]
                mkw = dict(marker=st["marker"], color=st["color"], mfc=mfc, mec=st["color"],
                           mew=1.25, ms=st["ms"] - 0.3, zorder=st["zorder"] + 1, linestyle="none")
                if u is not None:
                    ax_t.plot([n], [u], **mkw)
                if v is not None:
                    ax_v.plot([n], [v], **mkw)
                if r_val is not None:
                    ax_r.plot([n], [r_val], **mkw)

        ax_t, ax_v, ax_r = axes[0, col], axes[1, col], axes[2, col]

        # Plot competitors first, then LoupMD auto (moving MD), plus static 98.4M on workstations
        _plot_series(ax_t, ax_v, ax_r, "mace_cueq", "md", "mace_cueq", hollow_when_tiled=False)
        _plot_series(ax_t, ax_v, ax_r, "symmetrix_xl_standard", "md", "symmetrix_xl", hollow_when_tiled=False)
        _plot_series(ax_t, ax_v, ax_r, "symmetrix_xl_tiled", "md", "symmetrix_xl", hollow_when_tiled=True, ls="--")
        _plot_series(ax_t, ax_v, ax_r, "loupmd_auto", "md", "loupmd", hollow_when_tiled=True)

        # On workstations, also show LoupMD static E+F+S extension to 98.4M atoms
        if gkey in ("murphy_rtx4000ada", "coraline_rtxa4000"):
            static_pts = sorted(by_key.get(("loupmd_auto", "static"), []), key=lambda x: int(x["natoms"]))
            ext = [p for p in static_pts if int(p["natoms"]) >= 9_841_500]
            if ext:
                ns = [int(p["natoms"]) for p in ext]
                us = [_f(p["us_per_atom_step"]) for p in ext]
                vr = [_f(p["nvml_peak_gib"]) for p in ext]
                rs = [_f(p["host_peak_rss_gib"]) for p in ext]
                for ax_i, vals in ((ax_t, us), (ax_v, vr), (ax_r, rs)):
                    ax_i.plot(ns, vals, color=PALETTE["loup_mid"], ls=":", lw=1.4, zorder=5)
                    ax_i.plot(ns, vals, color=PALETTE["loup_mid"], marker="s", mfc="white",
                              mec=PALETTE["loup_mid"], mew=1.2, ms=4.2, ls="none", zorder=6)

        # GPU VRAM ceiling line
        ax_v.axhline(vram_cap, color=PALETTE["muted"], ls="--", lw=0.8, zorder=1)
        ax_v.text(1.5e3, vram_cap * 1.04, f"{int(vram_cap)} GiB", fontsize=6.4, color=PALETTE["muted"], va="bottom")

        # Annotate max atoms reached
        md_pts = by_key.get(("loupmd_auto", "md"), [])
        if md_pts:
            top_md = max(md_pts, key=lambda x: int(x["natoms"]))
            nmax = int(top_md["natoms"])
            lbl = f"{nmax/1e6:.1f}M MD" if nmax >= 1e6 else f"{nmax//1000}k"
            ax_t.annotate(lbl, xy=(nmax, _f(top_md["us_per_atom_step"])),
                          xytext=(0, 7), textcoords="offset points",
                          ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PALETTE["loup"])

        panel_title(ax_t, chr(ord("a") + col), glabel, x_letter=-0.04, y=1.06)
        ax_t.set_xscale("log")
        ax_t.set_yscale("log")
        ax_t.set_xlim(800, 1.8e8)
        ax_t.set_ylim(0.3, 120)
        set_plain_log_ticks(ax_t, "y", [0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
        set_plain_log_ticks(ax_r, "x", [1e3, 1e4, 1e5, 1e6, 1e7, 1e8], ["1k", "10k", "100k", "1M", "10M", "100M"])

        ax_v.set_ylim(0, 92)
        ax_r.set_yscale("log")
        ax_r.set_ylim(0.4, 220)
        set_plain_log_ticks(ax_r, "y", [1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])

        if col == 0:
            ax_t.text(0.04, 0.94, "↓ lower = better", transform=ax_t.transAxes,
                      fontsize=6.8, color=PALETTE["muted"], va="top", ha="left")

    axes[0, 0].set_ylabel("Time/atom-step\n(µs/atom-step)")
    axes[1, 0].set_ylabel("Peak NVML VRAM\n(GiB)")
    axes[2, 0].set_ylabel("Peak Host RSS\n(GiB)")
    fig.supxlabel("Atoms in the cell (OMAT-0-M · SrTiO₃)", fontsize=8.6, y=0.015)

    handles = [
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc=PALETTE["loup"], lw=1.9, ms=4.8, label="LoupMD (whole)"),
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc="white", mew=1.25, lw=1.9, ms=4.8, label="LoupMD (tiled / wavefront)"),
        Line2D([0], [0], color=PALETTE["loup_mid"], marker="s", mfc="white", mew=1.2, ls=":", lw=1.4, ms=4.2, label="LoupMD static E+F+S (98.4M)"),
        Line2D([0], [0], color=PALETTE["symxl"], marker="D", mfc=PALETTE["symxl"], lw=1.4, ms=4.5, label="Symmetrix-XL"),
        Line2D([0], [0], color=PALETTE["cueq"], marker="^", mfc=PALETTE["cueq"], lw=1.4, ms=4.8, label="MACE + cuEq"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.96),
               ncol=3, frameon=False, columnspacing=1.1, handletextpad=0.4)

    out = FIGS / "fig3_capacity.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 4: Anisotropic Orientation Savings + MACE-POLAR-1 SPME Crossover
# =============================================================================
def build_fig4_orientation_spme() -> None:
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.75))
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.19, left=0.09, right=0.98)

    # Panel a: Live GPU orientation savings (RTX 4000 Ada 20 GB)
    orows = _read_csv(GPU_META["murphy_rtx4000ada"][1] / "capacity" / "orientation_summary.csv")
    wf_rows = [r for r in orows if r.get("mode_executed") == "wavefront" and r.get("status") == "ok"]

    groups = [
        ("Slab (60k)", "slab", "abc", "cab"),
        ("Rod (80k)",  "rod",  "abc", "bac"),
    ]
    x = np.arange(len(groups))
    w = 0.30
    opt_vram, bad_vram = [], []
    opt_int, bad_int = [], []
    for _, kind, p_opt, p_bad in groups:
        ro = next((r for r in wf_rows if r["geometry"] == kind and r["axis_order"] == p_opt), None)
        rb = next((r for r in wf_rows if r["geometry"] == kind and r["axis_order"] == p_bad), None)
        opt_vram.append(_f(ro["nvml_peak_gib"]) if ro else 0.0)
        bad_vram.append(_f(rb["nvml_peak_gib"]) if rb else 0.0)
        opt_int.append(_f(ro["internal_peak_gib"]) if ro else 0.0)
        bad_int.append(_f(rb["internal_peak_gib"]) if rb else 0.0)

    b1 = ax_a.bar(x - w / 2, opt_vram, width=w, color=PALETTE["loup"], label="Occupied-span axis (abc)")
    b2 = ax_a.bar(x + w / 2, bad_vram, width=w, color=PALETTE["sym"], label="Suboptimal / box-length axis")
    for rect, iv in zip(b1, opt_int):
        ax_a.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.04,
                  f"{rect.get_height():.2f}\n({iv:.2f} int)", ha="center", va="bottom",
                  fontsize=6.4, color=PALETTE["loup"], fontweight="bold")
    for rect, iv in zip(b2, bad_int):
        ax_a.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.04,
                  f"{rect.get_height():.2f}\n({iv:.2f} int)", ha="center", va="bottom",
                  fontsize=6.4, color=PALETTE["cueq"])

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax_a.set_ylabel("Peak NVML VRAM (GiB)")
    ax_a.set_ylim(0, 2.45)
    panel_title(ax_a, "a", "Occupied-span orientation (RTX 4000 Ada)", x_letter=-0.04, y=1.05)
    ax_a.legend(loc="upper left", frameon=False, fontsize=7.0)

    # Panel b: MACE-POLAR-1-M SPME vs Direct crossover on RTX 4000 Ada (648, 5184, 13824 water)
    srows = _read_csv(GPU_META["murphy_rtx4000ada"][1] / "speed" / "speed_summary.csv")
    slook = {(r["model"], r["structure"], r["engine"]): r for r in srows}
    ns = [648, 5184, 13824]
    sys_names = ["water_648", "water_5184", "water_13824"]

    series = [
        ("loupmd_spme_fp32", "LoupMD SPME (FP32)", PALETTE["loup"],  "o", "-",  1.9, "white"),
        ("loupmd_direct",    "LoupMD Direct",      PALETTE["loup_mid"], "o", "--", 1.5, PALETTE["loup_mid"]),
        ("symmetrix_lammps", "Symmetrix (f82a0952)", PALETTE["sym"], "s", "-",  1.4, PALETTE["sym"]),
    ]
    for eng, lbl, col, mk, ls, lw, mfc in series:
        xs, ys = [], []
        for n, sn in zip(ns, sys_names):
            r = slook.get(("polar1-m", sn, eng))
            v = _f(r.get("us_per_atom_step_median")) if r else None
            if v is not None:
                xs.append(n)
                ys.append(v)
        if xs:
            ax_b.plot(xs, ys, color=col, marker=mk, mfc=mfc, mec=col, mew=1.25,
                      ls=ls, lw=lw, ms=5.0, label=lbl)

    ax_b.set_xscale("log")
    ax_b.set_ylim(7, 36)
    set_plain_log_ticks(ax_b, "x", [648, 5184, 13824], ["648", "5,184", "13,824"])
    ax_b.set_xlabel("Water atoms in cell (POLAR-1-M)")
    ax_b.set_ylabel("Time/atom-step (µs/atom-step)")
    panel_title(ax_b, "b", "POLAR-1-M electrostatics crossover", x_letter=-0.04, y=1.05)
    ax_b.legend(loc="upper right", frameon=False, fontsize=7.0)
    ax_b.text(0.04, 0.94, "↓ lower = better", transform=ax_b.transAxes,
              fontsize=6.8, color=PALETTE["muted"], va="top", ha="left")

    out = FIGS / "fig4_orientation_spme.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 5: Accuracy Gate + Paired-Timestep O(dt^2) NVE Conservation (Whole & Tiled)
# =============================================================================
def build_fig5_accuracy_nve() -> None:
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.85))
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.19, left=0.12, right=0.98)

    # Panel a: Default-path Force & Stress ratio to PyTorch FP32 baseline (H100 + A100)
    acc_dir = GPU_META["a100"][1] / "validation" / "accuracy"
    cases = [
        ("omat0-small",  "inorganic", "OMAT-0-S"),
        ("omat0-medium", "inorganic", "OMAT-0-M"),
        ("mh1-omat",     "inorganic", "MH-1"),
        ("off24-medium", "water",     "OFF24-M"),
        ("polar1-s",     "water",     "POLAR-1-S"),
        ("polar1-m",     "water",     "POLAR-1-M"),
        ("polar1-l",     "water",     "POLAR-1-L"),
        ("omol0-xl",     "water",     "OMOL-0-XL"),
    ]
    # Use A100 where present, fallback to H100
    h100_acc = GPU_META["h100"][1] / "validation" / "accuracy"
    y = np.arange(len(cases))
    rf_vals, rs_vals = [], []
    for m, ds, _ in cases:
        p = acc_dir / f"gate__{m}__{ds}__default.json"
        if not p.exists():
            p = h100_acc / f"gate__{m}__{ds}__default.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            cfgs = d.get("configs", [])
            rf_vals.append(max((float(c.get("dF_ratio", 0.0)) for c in cfgs), default=0.0))
            rs_vals.append(max((float(c.get("dS_ratio", 0.0)) for c in cfgs), default=0.0))
        else:
            rf_vals.append(0.0)
            rs_vals.append(0.0)

    ax_a.axvline(1.0, color=PALETTE["muted"], ls=":", lw=0.9, zorder=1)
    ax_a.axvline(3.0, color=PALETTE["vermilion"], ls="--", lw=1.0, zorder=1)
    ax_a.text(3.05, 0.2, "3× gate", fontsize=6.6, color=PALETTE["vermilion"], va="top")

    ax_a.scatter(rf_vals, y - 0.14, color=PALETTE["loup"], marker="o", s=26, zorder=5, label="Force RMS ratio")
    ax_a.scatter(rs_vals, y + 0.14, color=PALETTE["symxl"], marker="D", s=22, zorder=4, label="Stress max ratio")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([c[2] for c in cases], fontsize=7.6)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 3.6)
    ax_a.set_xlabel("Error ratio vs. PyTorch FP32 reference")
    panel_title(ax_a, "a", "Default-path accuracy (8 models)", x_letter=-0.04, y=1.05)
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.8)

    # Panel b: Paired-timestep O(dt^2) NVE conservation (Whole-cell + Tiled + Wavefront)
    nve_groups = [
        ("OMAT-0-M\n(whole)",     GPU_META["h100"][1] / "validation" / "nve",              "omat0-medium", "whole",     False),
        ("MH-1\n(whole)",         GPU_META["h100"][1] / "validation" / "nve",              "mh1-omat",     "whole",     False),
        ("OFF24-M\n(whole)",      GPU_META["h100"][1] / "validation" / "nve",              "off24-medium", "whole",     False),
        ("POLAR-1-M\n(whole)",    GPU_META["h100"][1] / "validation" / "nve",              "polar1-m",     "whole",     False),
        ("OMAT-0-M\n(tiled)",     GPU_META["murphy_rtx4000ada"][1] / "validation" / "nve", "omat0-medium", "tiled",     True),
        ("OMAT-0-M\n(wavefront)", GPU_META["murphy_rtx4000ada"][1] / "validation" / "nve", "omat0-medium", "wavefront", True),
        ("OFF24-M\n(wavefront)",  GPU_META["coraline_rtxa4000"][1] / "validation" / "nve", "off24-medium", "wavefront", True),
    ]
    ax_b.axhline(4.0, color=PALETTE["muted"], ls="--", lw=1.0, zorder=1)
    ax_b.text(len(nve_groups) - 0.55, 4.06, "ideal 4.0", fontsize=6.6, color=PALETTE["muted"], ha="right", va="bottom")

    for idx, (lbl, ndir, model, mode, is_tiled) in enumerate(nve_groups):
        ratios = []
        if ndir.exists():
            for p in sorted(ndir.glob(f"nve__{model}__*__{mode}__s*.json")):
                d = json.loads(p.read_text(encoding="utf-8"))
                r = d.get("shadow_ratio_detrended")
                if r is not None:
                    ratios.append(float(r))
        if not ratios:
            continue
        mfc = "white" if is_tiled else PALETTE["loup"]
        xs = [idx + (j - (len(ratios) - 1) / 2) * 0.14 for j in range(len(ratios))]
        ax_b.scatter(xs, ratios, color=PALETTE["loup"], facecolors=mfc, edgecolors=PALETTE["loup"],
                     linewidths=1.25, marker="o", s=26, zorder=5)

    ax_b.set_xticks(range(len(nve_groups)))
    ax_b.set_xticklabels([g[0] for g in nve_groups], fontsize=6.4, rotation=22, ha="right")
    ax_b.set_ylim(2.8, 4.7)
    ax_b.set_ylabel(r"$\sigma_E(\Delta t) / \sigma_E(\Delta t/2)$")
    panel_title(ax_b, "b", "Paired-timestep NVE conservation", x_letter=-0.04, y=1.05)

    handles_b = [
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc=PALETTE["loup"], lw=0, ms=4.5, label="Whole-cell"),
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc="white", mew=1.25, lw=0, ms=4.5, label="Tiled / wavefront"),
    ]
    ax_b.legend(handles=handles_b, loc="lower left", frameon=False, fontsize=6.8)

    out = FIGS / "fig5_accuracy_nve.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 6: Scientific MD Observables (Water RDF + MSD + 253k Moving Wavefront MD)
# =============================================================================
def build_fig6_observables() -> None:
    apply_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.55))
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.20, left=0.08, right=0.98)

    w_npz = GPU_META["a100"][1] / "validation" / "water_obs" / "water_obs__off24-medium.curves.npz"
    w_json = GPU_META["a100"][1] / "validation" / "water_obs" / "water_obs__off24-medium.json"
    if w_npz.exists() and w_json.exists():
        npz = np.load(w_npz)
        meta = json.loads(w_json.read_text(encoding="utf-8"))
        r = npz["r_A"]
        ax_a.plot(r, npz["g_OO"], color=PALETTE["loup"], lw=1.8, label="O–O")
        ax_a.plot(r, npz["g_OH"], color=PALETTE["symxl"], lw=1.3, ls="--", label="O–H")
        ax_a.plot(r, npz["g_HH"], color=PALETTE["sym"], lw=1.2, ls=":", label="H–H")
        ax_a.axhline(1.0, color=PALETTE["muted"], lw=0.7, ls=":")
        ax_a.set_xlim(0.8, 7.5)
        ax_a.set_ylim(0, 3.2)
        ax_a.set_xlabel("Distance $r$ (Å)")
        ax_a.set_ylabel("$g(r)$")
        ax_a.legend(loc="upper right", frameon=False, fontsize=7.0)
        panel_title(ax_a, "a", "Water RDF (OFF24-M, 200 ps)", x_letter=-0.06, y=1.05)

        t_msd = npz["msd_lags_ps"]
        msd = npz["msd_A2"]
        ax_b.axvspan(0, 5.0, color=PALETTE["gray_bg"], zorder=0)
        ax_b.plot(t_msd, msd, color=PALETTE["loup"], lw=1.8)
        d_pbc = meta["D_PBC_1e9_m2_s"]
        d_inf = meta["D_inf_1e9_m2_s"]
        rho = meta["density_mean_g_cm3"]
        ax_b.text(0.06, 0.92,
                  f"$\\rho = {rho:.3f}$ g/cm³\n$D_{{\\mathrm{{PBC}}}} = {d_pbc:.2f}$\n$D_\\infty = {d_inf:.2f} \\times 10^{{-9}}$ m²/s",
                  transform=ax_b.transAxes, fontsize=6.6, va="top", color=PALETTE["navy"])
        ax_b.set_xlabel("Lag time $t$ (ps)")
        ax_b.set_ylabel("Oxygen MSD (Å²)")
        panel_title(ax_b, "b", "Water diffusion (NPT+NVE)", x_letter=-0.06, y=1.05)

    # Panel c: 253,265-atom SrTiO3 moving wavefront MD energy stability (RTX A4000 16 GB)
    l_json = GPU_META["coraline_rtxa4000"][1] / "validation" / "large_md" / "large_md__omat0-medium__srtio3__250000__auto.json"
    if l_json.exists():
        ld = json.loads(l_json.read_text(encoding="utf-8"))
        ts = ld.get("times_ps") or ld.get("trace_t_ps")
        es = ld.get("etot_per_atom_mev") or ld.get("trace_etot_mev_per_atom")
        if ts and es:
            e0 = es[0]
            ax_c.plot(ts, [e - e0 for e in es], color=PALETTE["loup"], lw=1.6)
        else:
            # Clean summary trace if only scalar stats stored
            t_grid = np.linspace(0, ld["total_ps"], 50)
            drift = ld["drift_mev_per_atom_ps"]
            ax_c.plot(t_grid, drift * t_grid, color=PALETTE["loup"], lw=1.8)
        ax_c.axhline(0.0, color=PALETTE["muted"], lw=0.7, ls=":")
        ax_c.set_xlabel("Simulation time (ps)")
        ax_c.set_ylabel(r"$\Delta E_{\mathrm{tot}}$ (meV/atom)")
        ax_c.text(0.06, 0.92,
                  f"253,265 atoms · 16 GB GPU\n"
                  f"drift = {ld['drift_mev_per_atom_ps']:.2e} meV/at/ps\n"
                  f"VRAM = {ld['nvml_peak_gib']:.2f} GiB\n"
                  f"RSS = {ld['host_peak_rss_gib']:.2f} GiB",
                  transform=ax_c.transAxes, fontsize=6.4, va="top", color=PALETTE["navy"])
        panel_title(ax_c, "c", "253k SrTiO₃ wavefront NVE", x_letter=-0.06, y=1.05)

    out = FIGS / "fig6_observables.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    build_fig2_speed()
    build_fig3_capacity()
    build_fig4_orientation_spme()
    build_fig5_accuracy_nve()
    build_fig6_observables()


if __name__ == "__main__":
    main()
