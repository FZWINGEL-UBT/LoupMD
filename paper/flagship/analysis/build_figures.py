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
from matplotlib.patches import Patch
import numpy as np

from fig1_architecture import build_fig1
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
    "h100":              ("H100 80 GB",   DATA / "datacenter" / "h100",                80.0),
    "a100":              ("A100 40 GB",   DATA / "datacenter" / "a100",                40.0),
    "a100_80gb":         ("A100 80 GB",   DATA / "datacenter" / "a100_80gb",           80.0),
    "murphy_rtx4000ada": ("RTX 4000 Ada", DATA / "workstation" / "murphy_rtx4000ada",  20.0),
    "coraline_rtxa4000": ("RTX A4000",    DATA / "workstation" / "coraline_rtxa4000",  16.0),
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
# Fig. 2: Headline Speed Shootout (4-GPU Cleveland dot/dumbbell small-multiples)
# =============================================================================
def build_fig2_speed() -> None:
    apply_style()
    gpus = [
        ("h100",              "H100 80 GB"),
        ("a100",              "A100 40 GB"),
        ("murphy_rtx4000ada", "RTX 4000 Ada"),
        ("coraline_rtxa4000", "RTX A4000"),
    ]
    models = [
        ("omat0-small",  "srtio3_5000", "OMAT-0-S (5k)"),
        ("omat0-medium", "srtio3_5000", "OMAT-0-M (5k)"),
        ("off24-medium", "water_5184",  "OFF24-M (5.2k)"),
        ("mh1-omat",     "srtio3_5000", "MH-1 (5k)"),
        ("polar1-m",     "water_5184",  "POLAR-1-M (5.2k)"),
        ("polar1-s",     "water_648",   "POLAR-1-S (648)"),
        ("omol0-xl",     "water_648",   "OMOL-0-XL (648)"),
    ]
    engines = ["loupmd", "symmetrix_lammps", "symmetrix_xl", "mace_cueq", "mace_oeq"]

    # True 1:1 A4 text width with balanced panel margins (center of 4 panels = 0.580)
    left_m, right_m = 0.172, 0.988
    panel_mid_x = 0.5 * (left_m + right_m)
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 3.25), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.79, bottom=0.215, left=left_m, right=right_m)

    y_pos = np.arange(len(models))
    marker_ms = {
        "loupmd":           5.2,
        "symmetrix_lammps": 4.4,
        "symmetrix_xl":     4.4,
        "mace_cueq":        4.7,
        "mace_oeq":         4.6,
    }

    for idx, (gkey, glabel) in enumerate(gpus):
        ax = axes[idx]
        rows = _read_csv(GPU_META[gkey][1] / "speed" / "speed_summary.csv")
        lookup = {(r["model"], r["structure"], r["engine"]): r for r in rows}

        # Subtle horizontal tracking rails + divider between SR (5k) and POLAR/XL rows
        for m_idx in range(len(models)):
            ax.axhline(m_idx, color="#F0F2F5", lw=0.65, zorder=0)
        ax.axhline(3.5, color="#D8DDE3", lw=0.70, ls="--", zorder=1)

        for m_idx, (m, sys_name, _) in enumerate(models):
            row_vals: dict[str, tuple[float, float]] = {}
            for eng in engines:
                r = lookup.get((m, sys_name, eng))
                if not r:
                    continue
                val = _f(r.get("us_per_atom_step_median"))
                iqr = _f(r.get("us_per_atom_step_iqr")) or 0.0
                if val is not None and val > 0:
                    row_vals[eng] = (val, iqr)

            # Dumbbell connectors: cobalt for hero gap (LoupMD -> fastest rival), silver for rival span
            if len(row_vals) >= 2:
                xs_all = [v[0] for v in row_vals.values()]
                ax.plot([min(xs_all), max(xs_all)], [m_idx, m_idx],
                        color="#D0D5DC", lw=1.15, solid_capstyle="round", zorder=2)
                if "loupmd" in row_vals:
                    vl = row_vals["loupmd"][0]
                    comps = [v[0] for k, v in row_vals.items() if k != "loupmd"]
                    if comps:
                        ax.plot([vl, min(comps)], [m_idx, m_idx],
                                color="#7BA9D4", lw=1.65, solid_capstyle="round", zorder=3)

            # Separate only genuinely colliding cuEq/OEq triangle pairs (ratio < 1.48)
            y_nudge = {eng: 0.0 for eng in row_vals}
            if "mace_cueq" in row_vals and "mace_oeq" in row_vals:
                hi = max(row_vals["mace_cueq"][0], row_vals["mace_oeq"][0])
                lo = min(row_vals["mace_cueq"][0], row_vals["mace_oeq"][0])
                if hi / lo < 1.48:
                    y_nudge["mace_cueq"] = -0.19
                    y_nudge["mace_oeq"] = 0.19

            for eng in engines:
                if eng not in row_vals:
                    continue
                st = ENGINE_STYLE[eng]
                val, _iqr = row_vals[eng]
                # Crisp white halo separates foreground LoupMD dot and close competitor symbols cleanly
                halo_w = 0.65 if eng == "loupmd" else 0.45
                ax.plot(
                    [val], [m_idx + y_nudge[eng]],
                    marker=st["marker"], color=st["color"],
                    mfc=st["color"], mec="white", mew=halo_w,
                    markersize=marker_ms[eng], linestyle="none",
                    zorder=st["zorder"] + 2,
                )

            # Bold cobalt speedup callout left of LoupMD dot (or clean "not timed" note on A100 POLAR-1-M)
            if "loupmd" in row_vals:
                vl = row_vals["loupmd"][0]
                sp_sym = (row_vals["symmetrix_lammps"][0] / vl) if "symmetrix_lammps" in row_vals else None
                sp_cu = (row_vals["mace_cueq"][0] / vl) if "mace_cueq" in row_vals else None
                if sp_sym is not None:
                    txt = f"{sp_sym:.1f}×"
                elif sp_cu is not None:
                    txt = f"{sp_cu:.0f}×†"
                else:
                    txt = ""
                if txt:
                    ax.annotate(
                        txt, xy=(vl, m_idx), xytext=(-6.0, 0), textcoords="offset points",
                        fontsize=6.4, color=PALETTE["loup"], fontweight="bold",
                        va="center", ha="right", zorder=10,
                    )
            elif gkey == "a100" and m == "polar1-m" and "symmetrix_lammps" in row_vals:
                ax.annotate(
                    "not timed‡", xy=(row_vals["symmetrix_lammps"][0], m_idx),
                    xytext=(-6.5, 0), textcoords="offset points",
                    fontsize=5.8, color="#8C929A", style="italic",
                    va="center", ha="right", zorder=10,
                )

        ax.set_xscale("log")
        ax.set_xlim(0.011, 700)
        set_plain_log_ticks(ax, "x", [0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([m[2] for m in models], fontsize=7.4)
        ax.tick_params(axis="y", pad=4)
        panel_title(ax, chr(ord("a") + idx), glabel, x_letter_pt=-6.5, x_title_pt=5.5, y_pt=6.0, title_fs=8.2)

    # Invert shared y-axis once so OMAT-0-S is on top with clean breathing room for directional cue
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(models) - 0.45, -1.05)
    axes[0].text(0.04, 0.965, "← lower = better", transform=axes[0].transAxes,
                 fontsize=6.7, color=PALETTE["muted"], va="top", ha="left")

    # Center both x-axis label and explanatory note identically over the 4 panels
    fig.text(
        panel_mid_x, 0.078,
        "Time per atom-step (µs, moving 300 K MD)",
        ha="center", va="center", fontsize=8.4, color=PALETTE["navy"],
    )
    fig.text(
        panel_mid_x, 0.016,
        "Speedup labels: vs. Symmetrix (f82a0952); † vs. MACE + cuEq (Symmetrix unsupported); ‡ omitted (session timeout)",
        ha="center", va="bottom", fontsize=6.1, color=PALETTE["muted"],
    )

    handles = [
        Line2D([0], [0], color=ENGINE_STYLE[e]["color"], marker=ENGINE_STYLE[e]["marker"],
               mfc=ENGINE_STYLE[e]["color"], mec="white", mew=0.45,
               lw=0, ms=marker_ms[e], label=ENGINE_STYLE[e]["label"])
        for e in engines
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.545, 0.975),
               ncol=5, frameon=False, columnspacing=0.80, handletextpad=0.28, fontsize=7.2)

    out = FIGS / "fig2_speed.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 3: Single-GPU Capacity Scaling (Throughput + Log NVML VRAM + Log Host RSS)
# =============================================================================
def build_fig3_capacity() -> None:
    apply_style()
    gpus = [
        ("h100",              "H100 80 GB",   80.0),
        ("a100",              "A100 40 GB",   40.0),
        ("murphy_rtx4000ada", "RTX 4000 Ada", 20.0),
        ("coraline_rtxa4000", "RTX A4000",    16.0),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(TEXT_WIDTH_IN, 5.20), sharex=True, sharey="row")
    fig.subplots_adjust(wspace=0.15, hspace=0.22, top=0.81, bottom=0.09, left=0.11, right=0.985)

    for col, (gkey, glabel, vram_cap) in enumerate(gpus):
        rows = _read_csv(GPU_META[gkey][1] / "capacity" / "capacity_summary.csv")
        by_key: dict[tuple[str, str], list[dict[str, str]]] = {}
        for r in rows:
            if r.get("model") != "omat0-medium" or r.get("status") != "ok" or not r.get("natoms"):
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

            ax_t.plot(ns, us, color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, zorder=st["zorder"])
            ax_v.plot(ns, vr, color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, zorder=st["zorder"])
            ax_r.plot(ns, rs, color=st["color"], ls=ls, lw=st["lw"], alpha=alpha, zorder=st["zorder"])

            for p, n, u, v, r_val in zip(pts, ns, us, vr, rs):
                is_tiled = (
                    (p.get("plan_mode") in ("tiled", "wavefront"))
                    or (p.get("executed_host_state") == "True")
                    or (p.get("executed_wavefront") == "True")
                    or (eng_key == "symmetrix_xl_tiled")
                )
                mfc = "white" if (hollow_when_tiled and is_tiled) else st["color"]
                mkw = dict(marker=st["marker"], color=st["color"], mfc=mfc, mec=st["color"],
                           mew=1.2, ms=st["ms"] - 0.4, zorder=st["zorder"] + 1, linestyle="none")
                if u is not None:
                    ax_t.plot([n], [u], **mkw)
                if v is not None:
                    ax_v.plot([n], [v], **mkw)
                if r_val is not None:
                    ax_r.plot([n], [r_val], **mkw)

        ax_t, ax_v, ax_r = axes[0, col], axes[1, col], axes[2, col]

        _plot_series(ax_t, ax_v, ax_r, "mace_cueq", "md", "mace_cueq", hollow_when_tiled=False)
        _plot_series(ax_t, ax_v, ax_r, "symmetrix_xl_standard", "md", "symmetrix_xl", hollow_when_tiled=False)
        _plot_series(ax_t, ax_v, ax_r, "symmetrix_xl_tiled", "md", "symmetrix_xl", hollow_when_tiled=True, ls="--")
        _plot_series(ax_t, ax_v, ax_r, "loupmd_auto", "md", "loupmd", hollow_when_tiled=True)

        # Workstation host-wavefront moving MD extension up to 131M (A4000) / 155.9M (Ada)
        hwf_ext = []
        if gkey in ("murphy_rtx4000ada", "coraline_rtxa4000"):
            auto_md = sorted(by_key.get(("loupmd_auto", "md"), []), key=lambda x: int(x["natoms"]))
            hwf_md = sorted(by_key.get(("loupmd_host_wavefront", "md"), []), key=lambda x: int(x["natoms"]))
            hwf_ext = [p for p in hwf_md if int(p["natoms"]) > 9_841_500]
            if hwf_ext and auto_md:
                bridge = [auto_md[-1]] + hwf_ext
                ns = [int(p["natoms"]) for p in bridge]
                us = [_f(p["us_per_atom_step"]) for p in bridge]
                vr = [_f(p["nvml_peak_gib"]) for p in bridge]
                rs = [_f(p["host_peak_rss_gib"]) for p in bridge]
                st = ENGINE_STYLE["loupmd"]
                for ax_i, vals in ((ax_t, us), (ax_v, vr), (ax_r, rs)):
                    ax_i.plot(ns, vals, color=st["color"], ls="-", lw=st["lw"], zorder=st["zorder"])
                    ax_i.plot(ns[1:], vals[1:], marker=st["marker"], color=st["color"], mfc="white",
                              mec=st["color"], mew=1.2, ms=st["ms"] - 0.4, ls="none", zorder=st["zorder"] + 1)

        # Workstation static E+F+S extension to 98.4M atoms
        if gkey in ("murphy_rtx4000ada", "coraline_rtxa4000"):
            static_pts = sorted(by_key.get(("loupmd_auto", "static"), []), key=lambda x: int(x["natoms"]))
            ext = [p for p in static_pts if int(p["natoms"]) >= 9_841_500]
            if ext:
                ns = [int(p["natoms"]) for p in ext]
                us = [_f(p["us_per_atom_step"]) for p in ext]
                vr = [_f(p["nvml_peak_gib"]) for p in ext]
                rs = [_f(p["host_peak_rss_gib"]) for p in ext]
                for ax_i, vals in ((ax_t, us), (ax_v, vr), (ax_r, rs)):
                    ax_i.plot(ns, vals, color=PALETTE["loup_mid"], ls=":", lw=1.35, zorder=5)
                    ax_i.plot(ns, vals, color=PALETTE["loup_mid"], marker="s", mfc="white",
                              mec=PALETTE["loup_mid"], mew=1.15, ms=4.0, ls="none", zorder=6)
                # Static ceiling callout strictly below the moving MD curve
                top_st = ext[-1]
                ax_t.annotate(
                    "98.4M static",
                    xy=(int(top_st["natoms"]), _f(top_st["us_per_atom_step"])),
                    xytext=(4, -10), textcoords="offset points",
                    ha="right", va="top", fontsize=5.9, color=PALETTE["loup_mid"], fontweight="bold",
                )

        # GPU VRAM ceiling line + right-aligned label (zero collision with MACE+cuEq on left)
        ax_v.axhline(vram_cap, color=PALETTE["muted"], ls="--", lw=0.85, zorder=1)
        ax_v.text(2.6e8, vram_cap * 1.12, f"{int(vram_cap)} GiB", fontsize=6.3,
                  color=PALETTE["muted"], va="bottom", ha="right")

        # Annotate max MD atoms strictly inside panel bounds
        md_pts = list(by_key.get(("loupmd_auto", "md"), [])) + list(hwf_ext)
        if md_pts:
            top_md = max(md_pts, key=lambda x: int(x["natoms"]))
            nmax = int(top_md["natoms"])
            lbl = f"{nmax/1e6:.1f}M MD" if nmax >= 1e6 else f"{nmax//1000}k"
            y_off = 18 if gkey == "murphy_rtx4000ada" else 7
            ax_t.annotate(
                lbl, xy=(nmax, _f(top_md["us_per_atom_step"])),
                xytext=(5, y_off), textcoords="offset points",
                ha="right", va="bottom", fontsize=6.3, fontweight="bold", color=PALETTE["loup"],
            )

        # Clarify A100 40 GB Host RSS V-spike (Tier 3 host-state at 9.8M -> Tier 2 device wavefront at 14.8-21.3M)
        if gkey == "a100":
            ax_r.annotate(
                "Tier 3 host",
                xy=(9_841_500, 49.11), xytext=(-3, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=5.9, color=PALETTE["slate"],
            )
            ax_r.text(
                1.45e8, 2.2, "Tier 2\ndev. wf",
                ha="right", va="center", fontsize=5.9, color=PALETTE["loup"],
            )

        panel_title(ax_t, chr(ord("a") + col), glabel, x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.2)
        ax_t.set_xscale("log")
        ax_t.set_yscale("log")
        ax_t.set_xlim(750, 3.2e8)
        ax_t.set_ylim(0.3, 130)
        set_plain_log_ticks(ax_t, "y", [0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])

        # Row 2: Log NVML VRAM scale for 3x vertical clarity on 16-20 GB workstations
        ax_v.set_yscale("log")
        ax_v.set_ylim(0.24, 145)
        set_plain_log_ticks(ax_v, "y", [1, 3, 10, 30, 80], ["1", "3", "10", "30", "80"])

        # Row 3: Log Host RSS + alternating decade x-tick labels (all 6 ticks, zero label collisions)
        ax_r.set_yscale("log")
        ax_r.set_ylim(0.45, 310)
        set_plain_log_ticks(ax_r, "y", [1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        set_plain_log_ticks(ax_r, "x", [1e3, 1e4, 1e5, 1e6, 1e7, 1e8], ["1k", "", "100k", "", "10M", ""])

        if col == 0:
            ax_t.text(0.04, 0.94, "↓ lower = better", transform=ax_t.transAxes,
                      fontsize=6.6, color=PALETTE["muted"], va="top", ha="left")

    axes[0, 0].set_ylabel("Time per atom-step\n(µs)")
    axes[1, 0].set_ylabel("Peak NVML VRAM\n(GiB)")
    axes[2, 0].set_ylabel("Peak Host RSS\n(GiB)")
    fig.supxlabel("Atoms in the cell (OMAT-0-M · SrTiO₃)", fontsize=8.5, y=0.015)

    # Balanced 2x3 frameless top legend matching owner reference #2
    handles = [
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc=PALETTE["loup"], lw=1.8, ms=4.5, label="LoupMD (MD)"),
        Line2D([0], [0], color=PALETTE["symxl"], marker="D", mfc=PALETTE["symxl"], lw=1.4, ms=4.3, label="Symmetrix-XL"),
        Line2D([0], [0], color=PALETTE["cueq"], marker="^", mfc=PALETTE["cueq"], lw=1.4, ms=4.6, label="MACE + cuEq"),
        Line2D([0], [0], color=PALETTE["loup_mid"], marker="s", mfc="white", mew=1.15, ls=":", lw=1.35, ms=4.0, label="LoupMD static E+F+S"),
        Line2D([0], [0], color=PALETTE["slate"], marker="o", mfc="white", mew=1.2, lw=0, ms=4.5, label="tiled / wavefront"),
        Line2D([0], [0], color=PALETTE["muted"], ls="--", lw=0.9, label="GPU VRAM limit"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.985),
               ncol=3, frameon=False, columnspacing=1.25, handletextpad=0.4, fontsize=7.4)

    out = FIGS / "fig3_capacity.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 4: Anisotropic Orientation Savings + MACE-POLAR-1 SPME Crossover
# =============================================================================
def build_fig4_orientation_spme() -> None:
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.85))
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.19, left=0.09, right=0.985)

    # Panel a: Live GPU orientation savings (RTX 4000 Ada 20 GB) — stacked pool + overhead
    orows = _read_csv(GPU_META["murphy_rtx4000ada"][1] / "capacity" / "orientation_summary.csv")
    wf_rows = [r for r in orows if r.get("mode_executed") == "wavefront" and r.get("status") == "ok"]

    groups = [
        ("Slab (60k)", "slab", "abc", "cab", "abc", "cab\n(box)"),
        ("Rod (80k)",  "rod",  "abc", "bac", "abc", "bac"),
    ]
    x = np.arange(len(groups))
    w = 0.32
    opt_tot, bad_tot = [], []
    opt_int, bad_int = [], []
    for _, kind, p_opt, p_bad, _, _ in groups:
        ro = next((r for r in wf_rows if r["geometry"] == kind and r["axis_order"] == p_opt), None)
        rb = next((r for r in wf_rows if r["geometry"] == kind and r["axis_order"] == p_bad), None)
        opt_tot.append(_f(ro["nvml_peak_gib"]) if ro else 0.0)
        bad_tot.append(_f(rb["nvml_peak_gib"]) if rb else 0.0)
        opt_int.append(_f(ro["internal_peak_gib"]) if ro else 0.0)
        bad_int.append(_f(rb["internal_peak_gib"]) if rb else 0.0)

    opt_ovh = [t - i for t, i in zip(opt_tot, opt_int)]
    bad_ovh = [t - i for t, i in zip(bad_tot, bad_int)]

    # Lower bar: internal wavefront pool; upper tint: CUDA/NVML runtime overhead
    ax_a.bar(x - w / 2 - 0.02, opt_int, width=w, color=PALETTE["loup"], edgecolor="none", zorder=3)
    ax_a.bar(x - w / 2 - 0.02, opt_ovh, bottom=opt_int, width=w, color=PALETTE["loup_soft"], edgecolor="none", zorder=3)
    ax_a.bar(x + w / 2 + 0.02, bad_int, width=w, color=PALETTE["symxl"], edgecolor="none", zorder=3)
    ax_a.bar(x + w / 2 + 0.02, bad_ovh, bottom=bad_int, width=w, color=PALETTE["stem"], edgecolor="none", zorder=3)

    # Bar peak labels, axis-order sub-labels, and headline savings badges
    for i, (g_lbl, _, _, _, lbl_opt, lbl_bad) in enumerate(groups):
        xo = x[i] - w / 2 - 0.02
        xb = x[i] + w / 2 + 0.02
        ax_a.text(xo, opt_tot[i] + 0.04, f"{opt_tot[i]:.2f}", ha="center", va="bottom",
                  fontsize=6.7, color=PALETTE["loup"], fontweight="bold")
        ax_a.text(xb, bad_tot[i] + 0.04, f"{bad_tot[i]:.2f}", ha="center", va="bottom",
                  fontsize=6.7, color=PALETTE["cueq"])
        # Clean axis-order labels inside lower solid pool bar (white bold ink)
        ax_a.text(xo, 0.08, lbl_opt, ha="center", va="bottom", fontsize=6.4, color="#FFFFFF", fontweight="bold", zorder=4)
        ax_a.text(xb, 0.08, lbl_bad, ha="center", va="bottom", fontsize=6.2, color="#FFFFFF", fontweight="bold",
                  linespacing=0.95, zorder=4)

        vram_pct = round(100.0 * (bad_tot[i] - opt_tot[i]) / bad_tot[i])
        pool_x = bad_int[i] / opt_int[i]
        y_badge = max(opt_tot[i], bad_tot[i]) + 0.24
        ax_a.text(x[i], y_badge, f"\u2212{vram_pct}% VRAM\n{pool_x:.2f}× pool",
                  ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=PALETTE["loup"],
                  linespacing=1.15,
                  bbox=dict(boxstyle="round,pad=0.20", fc=PALETTE["loup_light"], ec="none"))

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([g[0] for g in groups], fontsize=8.0)
    ax_a.set_xlim(-0.58, 1.58)
    ax_a.set_ylabel("Peak NVML VRAM (GiB)")
    ax_a.set_ylim(0, 3.05)
    ax_a.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    panel_title(ax_a, "a", "Occupied-span orientation (RTX 4000 Ada)",
                x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.2)

    leg_a = [
        Patch(facecolor=PALETTE["loup"], label="Occupied-span pool (abc)"),
        Patch(facecolor=PALETTE["symxl"], label="Suboptimal axis pool"),
        Patch(facecolor=PALETTE["loup_soft"], label="CUDA / NVML overhead"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", frameon=False, fontsize=6.5,
                handlelength=1.1, handletextpad=0.4, labelspacing=0.25)

    # Panel b: MACE-POLAR-1-M SPME vs Direct crossover (RTX 4000 Ada) — log y-scale + zoomed inset
    srows = _read_csv(GPU_META["murphy_rtx4000ada"][1] / "speed" / "speed_summary.csv")
    slook = {(r["model"], r["structure"], r["engine"]): r for r in srows}
    ns = [648, 5184, 13824]
    sys_names = ["water_648", "water_5184", "water_13824"]

    series = [
        ("loupmd_spme_fp32", "LoupMD SPME (FP32)",  PALETTE["loup"],     "o", "-",  1.8, "white"),
        ("loupmd_direct",    "LoupMD Direct",       PALETTE["loup_mid"], "o", "--", 1.5, PALETTE["loup_mid"]),
        ("symmetrix_lammps", "Symmetrix (f82a0952)", PALETTE["sym"],     "s", "-",  1.4, PALETTE["sym"]),
    ]
    plotted: dict[str, tuple[list[int], list[float]]] = {}
    for eng, lbl, col, mk, ls, lw, mfc in series:
        xs, ys = [], []
        for n, sn in zip(ns, sys_names):
            r = slook.get(("polar1-m", sn, eng))
            v = _f(r.get("us_per_atom_step_median")) if r else None
            if v is not None:
                xs.append(n)
                ys.append(v)
        if xs:
            plotted[eng] = (xs, ys)
            ax_b.plot(xs, ys, color=col, marker=mk, mfc=mfc, mec=col, mew=1.2,
                      ls=ls, lw=lw, ms=4.2, label=lbl, zorder=5 if "spme" in eng else 4)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(480, 21000)
    ax_b.set_ylim(7.6, 44.0)
    set_plain_log_ticks(ax_b, "x", [648, 5184, 13824], ["648", "5\u2009184", "13\u2009824"])
    set_plain_log_ticks(ax_b, "y", [10, 15, 20, 30], ["10", "15", "20", "30"])
    ax_b.set_xlabel("Water atoms in cell (POLAR-1-M)")
    ax_b.set_ylabel("Time per atom-step (µs)")
    panel_title(ax_b, "b", "POLAR-1-M electrostatics (RTX 4000 Ada)",
                x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.2)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.4, handlelength=1.6, labelspacing=0.22)
    ax_b.text(0.03, 0.03, "↓ lower = better", transform=ax_b.transAxes,
              fontsize=6.4, color=PALETTE["muted"], va="bottom", ha="left")

    # Compact zoomed inset strictly inside open middle band (below Symmetrix at 23.3, above outer LoupMD curves)
    ax_in = ax_b.inset_axes([0.35, 0.35, 0.61, 0.27])
    for eng, _, col, mk, ls, lw, mfc in series[:2]:
        xs, ys = plotted[eng]
        ax_in.plot(xs, ys, color=col, marker=mk, mfc=mfc, mec=col, mew=1.15,
                   ls=ls, lw=lw, ms=3.6, zorder=5 if "spme" in eng else 4)
    ax_in.axvline(5700, color=PALETTE["muted"], ls=":", lw=0.8, zorder=1)
    ax_in.text(5950, 12.75, "crossover\n~5.7k", fontsize=5.5, color=PALETTE["muted"],
               ha="left", va="top", linespacing=1.05)
    ax_in.text(13824, 11.38, "SPME 11.6", fontsize=5.7, color=PALETTE["loup"], fontweight="bold", ha="right", va="top")
    ax_in.text(13824, 12.40, "Direct 12.2", fontsize=5.7, color=PALETTE["loup_mid"], ha="right", va="bottom")
    ax_in.set_xscale("log")
    ax_in.set_xlim(3800, 17500)
    ax_in.set_ylim(10.80, 12.90)
    set_plain_log_ticks(ax_in, "x", [5184, 13824], ["5.2k", "13.8k"])
    ax_in.set_yticks([11.0, 11.8, 12.6])
    ax_in.tick_params(labelsize=5.9, length=2.2, pad=1.5)
    ax_in.patch.set_facecolor("#FFFFFF")
    ax_in.patch.set_alpha(0.95)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(True)
        ax_in.spines[sp].set_color(PALETTE["gray_border"])
        ax_in.spines[sp].set_linewidth(0.6)
    for sp in ("left", "bottom"):
        ax_in.spines[sp].set_color(PALETTE["slate"])
        ax_in.spines[sp].set_linewidth(0.6)

    out = FIGS / "fig4_orientation_spme.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 5: Accuracy Gate + Paired-Timestep O(dt^2) NVE Conservation (Whole & Tiled)
# =============================================================================
def build_fig5_accuracy_nve() -> None:
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH_IN, 2.95),
        gridspec_kw={"width_ratios": [1.0, 1.24]},
    )
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.20, left=0.125, right=0.985)

    # Panel a: Default-path Force max & Stress max ratio vs PyTorch FP32 reference
    acc_dir = GPU_META["a100"][1] / "validation" / "accuracy"
    h100_acc = GPU_META["h100"][1] / "validation" / "accuracy"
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

    # Stop 1x dotted line below the top "← lower = better" header strip so zero line crosses text
    ax_a.plot([1.0, 1.0], [len(cases) - 0.35, -0.38], color=PALETTE["muted"], ls=":", lw=0.9, zorder=1)
    ax_a.axvline(3.0, color=PALETTE["vermilion"], ls="--", lw=1.0, zorder=1)
    ax_a.text(1.06, 7.38, "1× (FP32)", fontsize=6.2, color=PALETTE["muted"], va="bottom", ha="left")
    ax_a.text(3.06, -0.35, "3× gate", fontsize=6.4, color=PALETTE["vermilion"], va="top", ha="left")

    # Subtle row stems for visual alignment
    for yi, rf, rs in zip(y, rf_vals, rs_vals):
        ax_a.plot([0.0, max(rf, rs)], [yi, yi], color=PALETTE["gray_bg"], lw=0.8, zorder=1)

    ax_a.scatter(rf_vals, y - 0.14, color=PALETTE["loup"], marker="o", s=24, zorder=5, label="Force max ratio")
    ax_a.scatter(rs_vals, y + 0.14, color=PALETTE["symxl"], marker="D", s=20, zorder=4, label="Stress max ratio")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([c[2] for c in cases], fontsize=7.5)
    ax_a.invert_yaxis()
    ax_a.set_ylim(len(cases) - 0.35, -1.05)
    ax_a.set_xlim(0.0, 3.65)
    ax_a.set_xticks([0, 1, 2, 3])
    ax_a.set_xticklabels(["0", "1×", "2×", "3×"])
    ax_a.set_xlabel("Error ratio vs. PyTorch FP32 reference")
    ax_a.text(0.03, 0.97, "← lower = better", transform=ax_a.transAxes,
              fontsize=6.5, color=PALETTE["muted"], va="top", ha="left")
    panel_title(ax_a, "a", "Default-path accuracy (8 models)",
                x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.2)
    # Place legend cleanly inside the open zone left of x=3.0 (rows 3-7 all have x <= 0.87)
    ax_a.legend(
        loc="center right", bbox_to_anchor=(0.80, 0.38),
        frameon=True, facecolor="#FFFFFF", framealpha=0.95, edgecolor="none",
        fontsize=6.6, handletextpad=0.25, borderpad=0.25,
    )

    # Panel b: Paired-timestep O(dt^2) NVE conservation (Whole-cell vs Tiled / Wavefront)
    nve_groups = [
        ("OMAT\n0-M",   GPU_META["h100"][1] / "validation" / "nve",              "omat0-medium", "whole",     False),
        ("MH-1",        GPU_META["h100"][1] / "validation" / "nve",              "mh1-omat",     "whole",     False),
        ("OFF24\n-M",   GPU_META["h100"][1] / "validation" / "nve",              "off24-medium", "whole",     False),
        ("POLAR\n1-M",  GPU_META["h100"][1] / "validation" / "nve",              "polar1-m",     "whole",     False),
        ("OMAT\ntiled", GPU_META["murphy_rtx4000ada"][1] / "validation" / "nve", "omat0-medium", "tiled",     True),
        ("OMAT\nwf",    GPU_META["murphy_rtx4000ada"][1] / "validation" / "nve", "omat0-medium", "wavefront", True),
        ("OFF24\nwf",   GPU_META["coraline_rtxa4000"][1] / "validation" / "nve", "off24-medium", "wavefront", True),
    ]
    ax_b.axhline(4.0, color=PALETTE["muted"], ls="--", lw=0.95, zorder=1)
    ax_b.axvline(3.5, color=PALETTE["stem"], ls=":", lw=1.0, zorder=1)
    # "ideal 4.0" placed in open left region above OMAT-0-M whole (3.53-3.64) — zero marker overlap
    ax_b.text(-0.42, 4.05, "ideal 4.0", fontsize=6.5, color=PALETTE["muted"], ha="left", va="bottom")

    # Crisp group headers above each side of the divider
    ax_b.text(1.5, 4.66, "Whole-cell", fontsize=6.8, color=PALETTE["slate"], ha="center", va="top")
    ax_b.text(5.0, 4.66, "Tiled / Wavefront", fontsize=6.8, color=PALETTE["slate"], ha="center", va="top")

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
        xs = [idx + (j - (len(ratios) - 1) / 2) * 0.15 for j in range(len(ratios))]
        ax_b.scatter(xs, ratios, color=PALETTE["loup"], facecolors=mfc, edgecolors=PALETTE["loup"],
                     linewidths=1.25, marker="o", s=24, zorder=5)

    ax_b.set_xticks(range(len(nve_groups)))
    ax_b.set_xticklabels([g[0] for g in nve_groups], fontsize=6.7, linespacing=1.05)
    ax_b.set_xlim(-0.55, len(nve_groups) - 0.45)
    ax_b.set_ylim(2.90, 4.78)
    ax_b.set_yticks([3.0, 3.5, 4.0, 4.5])
    ax_b.set_ylabel(r"$\sigma_E(\Delta t) / \sigma_E(\Delta t/2)$")
    panel_title(ax_b, "b", "Paired-timestep NVE conservation",
                x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.2)

    handles_b = [
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc=PALETTE["loup"], lw=0, ms=4.4, label="Whole-cell"),
        Line2D([0], [0], color=PALETTE["loup"], marker="o", mfc="white", mew=1.25, lw=0, ms=4.4, label="Tiled / wavefront"),
    ]
    ax_b.legend(handles=handles_b, loc="lower left", frameon=False, fontsize=6.6, handletextpad=0.3)

    out = FIGS / "fig5_accuracy_nve.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# =============================================================================
# Fig. 6: Scientific MD Observables (Water RDF + MSD + 253k Tiled NVE Trace)
# =============================================================================
def build_fig6_observables() -> None:
    apply_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.55))
    fig.subplots_adjust(wspace=0.44, top=0.81, bottom=0.20, left=0.075, right=0.985)

    w_npz = GPU_META["a100"][1] / "validation" / "water_obs" / "water_obs__off24-medium.curves.npz"
    w_json = GPU_META["a100"][1] / "validation" / "water_obs" / "water_obs__off24-medium.json"
    if w_npz.exists() and w_json.exists():
        npz = np.load(w_npz)
        meta = json.loads(w_json.read_text(encoding="utf-8"))
        r = npz["r_A"]

        # Panel a: Water RDF starting at r = 1.4 Å (omitting covalent O-H peak at 0.97 Å)
        ax_a.plot(r, npz["g_OO"], color=PALETTE["loup"], lw=1.8, label="O–O", zorder=4)
        ax_a.plot(r, npz["g_OH"], color=PALETTE["slate"], lw=1.4, ls="--", label="O–H", zorder=3)
        ax_a.plot(r, npz["g_HH"], color=PALETTE["symxl"], lw=1.35, ls=":", label="H–H", zorder=2)
        ax_a.axhline(1.0, color=PALETTE["muted"], lw=0.7, ls=":", zorder=1)
        ax_a.set_xlim(1.4, 7.5)
        ax_a.set_ylim(0.0, 3.65)
        ax_a.set_xticks([2, 3, 4, 5, 6, 7])
        ax_a.set_yticks([0, 1, 2, 3])
        ax_a.set_xlabel("Distance $r$ (Å)")
        ax_a.set_ylabel("$g(r)$")
        ax_a.legend(loc="upper right", frameon=False, fontsize=6.8, handlelength=1.7, labelspacing=0.25)
        panel_title(ax_a, "a", "Water RDF (OFF24-M)",
                    x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.1)

        # Panel b: Oxygen MSD + ballistic band labeled vertically (matching owner ref #1)
        t_msd = npz["msd_lags_ps"]
        msd = npz["msd_A2"]
        ax_b.axvspan(0.0, 5.0, color=PALETTE["gray_bg"], zorder=0)
        ax_b.text(2.5, 16.5, "ballistic", rotation=90, ha="center", va="center",
                  fontsize=6.5, color=PALETTE["muted"], zorder=2)
        ax_b.plot(t_msd, msd, color=PALETTE["loup"], lw=1.8, zorder=4)
        d_pbc = meta["D_PBC_1e9_m2_s"]
        d_pbc_err = meta.get("D_PBC_sem_1e9_m2_s", 0.05)
        d_inf = meta["D_inf_1e9_m2_s"]
        rho = meta["density_mean_g_cm3"]
        ax_b.text(
            0.165, 0.965,
            f"$\\rho = {rho:.3f}$ g/cm³\n"
            f"$D_{{\\mathrm{{PBC}}}} = {d_pbc:.2f} \\pm {d_pbc_err:.2f}$\n"
            f"  $\\times 10^{{-9}}$ m²/s\n"
            f"$D_\\infty = {d_inf:.2f} \\times 10^{{-9}}$ m²/s",
            transform=ax_b.transAxes, fontsize=5.9, va="top", ha="left",
            color=PALETTE["navy"], linespacing=1.20,
        )
        ax_b.set_xlim(0.0, 38.0)
        ax_b.set_ylim(0.0, 35.0)
        ax_b.set_xticks([0, 10, 20, 30])
        ax_b.set_yticks([0, 10, 20, 30])
        ax_b.set_xlabel("Lag time $t$ (ps)")
        ax_b.set_ylabel("Oxygen MSD (Å²)")
        panel_title(ax_b, "b", "Water diffusion",
                    x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.1)

    # Panel c: REAL 253,265-atom SrTiO3 Tier-1 folded-tiled NVE trajectory (RTX A4000 16 GB)
    l_json = GPU_META["coraline_rtxa4000"][1] / "validation" / "large_md" / "large_md__omat0-medium__srtio3__250000__auto.json"
    if l_json.exists():
        ld = json.loads(l_json.read_text(encoding="utf-8"))
        series_path = l_json.parent / ld["series_file"]
        if not series_path.exists():
            raise FileNotFoundError(f"Missing real NVE trajectory series file: {series_path}")
        s_npz = np.load(series_path)
        t_ps = np.asarray(s_npz["t_ps"], dtype=float)
        e_tot = np.asarray(s_npz["e_tot_eV"], dtype=float)
        natoms = int(ld["natoms"])
        de_uev = (e_tot - e_tot[0]) * 1e6 / natoms

        slope, intercept = np.polyfit(t_ps, de_uev, 1)
        ax_c.axhline(0.0, color=PALETTE["muted"], lw=0.7, ls=":", zorder=1)
        ax_c.plot(t_ps, de_uev, color=PALETTE["loup"], lw=1.45, zorder=4, label="NVE trace")
        ax_c.plot(t_ps, slope * t_ps + intercept, color=PALETTE["cueq"], lw=0.9, ls="--", zorder=5, label="linear fit")

        drift_uev = ld["drift_mev_per_atom_ps"] * 1000.0
        ax_c.set_xlim(0.0, 5.0)
        ax_c.set_ylim(-27.0, 3.5)
        ax_c.set_xticks([0, 1, 2, 3, 4, 5])
        ax_c.set_yticks([-25, -20, -15, -10, -5, 0])
        ax_c.set_xlabel("Simulation time (ps)")
        ax_c.set_ylabel(r"$\Delta E_{\mathrm{tot}}$ (µeV/atom)")
        ax_c.text(
            0.97, 0.05,
            f"{thin_int(natoms)} atoms · 16 GB GPU\n"
            f"drift = {drift_uev:.2f} µeV atom⁻¹ ps⁻¹\n"
            f"VRAM = {ld['nvml_peak_gib']:.2f} GiB\n"
            f"RSS = {ld['host_peak_rss_gib']:.2f} GiB",
            transform=ax_c.transAxes, fontsize=5.8, va="bottom", ha="right",
            color=PALETTE["navy"], linespacing=1.22,
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec="none", alpha=0.90),
        )
        panel_title(ax_c, "c", "253k SrTiO₃ tiled NVE",
                    x_letter_pt=-6.5, x_title_pt=5.5, y_pt=5.5, title_fs=8.1)

    out = FIGS / "fig6_observables.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    build_fig1(FIGS / "fig1_architecture.pdf")
    build_fig2_speed()
    build_fig3_capacity()
    build_fig4_orientation_spme()
    build_fig5_accuracy_nve()
    build_fig6_observables()


if __name__ == "__main__":
    main()
