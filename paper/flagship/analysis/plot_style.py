"""Shared publication-grade plotting theme for LoupMD flagship figures.

Follows the owner's minimalist Nature/Tufte focal-blue vs. muted-grey hierarchy:
- Focal cobalt blue (#1B5E9E) for LoupMD (filled circle = whole-cell, hollow
  white-filled circle = tiled/wavefront execution).
- Distinct neutral greys + distinct markers for all competing engines.
- No top/right spines, no gridlines, clean plain-number log ticks, bold
  lowercase panel letters flush top-left above each panel with fixed physical
  point offsets, frameless top legend.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
from matplotlib.transforms import offset_copy

# Exact A4 text width with 22 mm left/right margins: 210 - 44 = 166 mm = 6.535 in
TEXT_WIDTH_IN = 6.535

# Focal cobalt blue vs. muted neutral grey hierarchy (inherently colorblind- and grayscale-safe)
PALETTE = {
    "loup": "#1B5E9E",       # Focal cobalt blue (LoupMD primary)
    "loup_mid": "#4A89C4",   # Secondary cobalt blue (e.g., second LoupMD tier/curve)
    "loup_soft": "#8AB5DC",  # Soft cobalt accent for diagrams/stacked bars
    "loup_light": "#E3EFF9", # Soft cobalt tint for callouts/boxes
    "loup_pale": "#F3F8FC",  # Subtle cobalt wash for container backgrounds
    "sym": "#BDBDBD",        # Light-mid grey: Symmetrix (f82a0952, Kokkos)
    "symxl": "#8C8C8C",      # Medium grey: Symmetrix-XL
    "cueq": "#636363",       # Charcoal grey: MACE + cuEq
    "oeq": "#4A4A4A",        # Dark charcoal: MACE + OpenEq
    "vermilion": "#B84A27",  # Accent strictly for error/limit/3-sweep contrast
    "vermilion_light": "#F8E5DE",
    "navy": "#1A1A1A",       # Primary crisp black-charcoal ink
    "slate": "#555555",      # Secondary axis/spine ink
    "muted": "#888888",      # Subtle directional cues ("↓ lower = better")
    "stem": "#D9D9D9",       # Subtle horizontal stem / divider grey
    "gray_bg": "#EDEDED",    # Shaded warmup / ballistic / discarded band
    "gray_card": "#F5F6F7",  # Crisp neutral grey box fill
    "gray_border": "#C4C8CC",
}

ENGINE_STYLE = {
    "loupmd":           dict(label="LoupMD",               color=PALETTE["loup"],  marker="o", ls="-", lw=1.9, ms=4.8, zorder=6),
    "symmetrix_lammps": dict(label="Symmetrix (f82a0952)", color=PALETTE["sym"],   marker="s", ls="-", lw=1.4, ms=4.4, zorder=4),
    "symmetrix_xl":     dict(label="Symmetrix-XL",         color=PALETTE["symxl"], marker="D", ls="-", lw=1.4, ms=4.3, zorder=3),
    "mace_cueq":        dict(label="MACE + cuEq",          color=PALETTE["cueq"],  marker="^", ls="-", lw=1.4, ms=4.7, zorder=2),
    "mace_oeq":         dict(label="MACE + OEq",           color=PALETTE["oeq"],   marker="v", ls="-", lw=1.3, ms=4.4, zorder=2),
}

TIER_STYLE = {
    "whole":        dict(label="Tier 0: Whole-Cell",       color="#1B5E9E", marker="o", mfc="#1B5E9E"),
    "folded_plain": dict(label="Tier 1: Folded Tiled",     color="#1B5E9E", marker="o", mfc="white"),
    "device_wave":  dict(label="Tier 2: Device Wavefront", color="#1B5E9E", marker="o", mfc="white"),
    "host_plain":   dict(label="Tier 3: Host-State",       color="#4A89C4", marker="s", mfc="white"),
    "host_wave":    dict(label="Tier 4: Host Wavefront",   color="#1B5E9E", marker="s", mfc="white"),
}


def apply_style() -> None:
    """Apply clean Nature/Tufte minimalist matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 8.6,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.6,
        "axes.edgecolor": PALETTE["navy"],
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.color": PALETTE["navy"],
        "ytick.color": PALETTE["navy"],
        "text.color": PALETTE["navy"],
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
    x_letter_pt: float = -7.0,
    x_title_pt: float = 5.5,
    y_pt: float = 5.5,
    title_fs: float = 8.4,
    letter_fs: float = 10.5,
) -> None:
    """Place bold lowercase panel letter flush top-left next to a regular-weight title.

    Uses physical point offsets from the top-left corner (0, 1) of ``ax.transAxes``
    so the letter-to-title gap is identical on 2-, 3-, and 4-column grids and never
    collides regardless of subplot width.
    """
    fig = ax.figure
    t_letter = offset_copy(ax.transAxes, fig=fig, x=x_letter_pt, y=y_pt, units="points")
    t_title = offset_copy(ax.transAxes, fig=fig, x=x_title_pt, y=y_pt, units="points")
    ax.text(
        0.0, 1.0, letter,
        transform=t_letter,
        fontsize=letter_fs,
        fontweight="bold",
        color=PALETTE["navy"],
        va="bottom",
        ha="left",
    )
    ax.text(
        0.0, 1.0, title,
        transform=t_title,
        fontsize=title_fs,
        fontweight="normal",
        color=PALETTE["navy"],
        va="bottom",
        ha="left",
    )


def panel_label(
    ax: plt.Axes,
    letter: str,
    x_pt: float = -7.0,
    y_pt: float = 5.5,
    letter_fs: float = 10.5,
) -> None:
    """Place a crisp bold lowercase panel identifier ('a', 'b', ...) using point offsets."""
    t_letter = offset_copy(ax.transAxes, fig=ax.figure, x=x_pt, y=y_pt, units="points")
    ax.text(
        0.0, 1.0, letter,
        transform=t_letter,
        fontsize=letter_fs,
        fontweight="bold",
        color=PALETTE["navy"],
        va="bottom",
        ha="left",
    )


def set_plain_log_ticks(ax: plt.Axes, axis: str, vals: list[float], labels: list[str] | None = None) -> None:
    """Apply clean plain-number log ticks (e.g. 1, 3, 10, 30, 100 or 10k, 100k, 1M, 10M)."""
    if labels is None:
        labels = [str(int(v)) if v == int(v) else f"{v:g}" for v in vals]
    loc = FixedLocator(vals)
    fmt = FixedFormatter(labels)
    if axis == "x":
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_locator(FixedLocator([]))
    else:
        ax.yaxis.set_major_locator(loc)
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_locator(FixedLocator([]))


def thin_int(n: int | float) -> str:
    """Format integer with thin-space thousands separators for figure annotations."""
    return f"{int(round(n)):,}".replace(",", "\u2009")
