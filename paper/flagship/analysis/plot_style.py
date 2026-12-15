"""Shared publication-grade plotting theme for LoupMD flagship figures.

Uses an Okabe-Ito colorblind-safe palette with verified grayscale luminance
separation and redundant marker / linestyle encoding.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Exact A4 text width with 22 mm left/right margins: 210 - 44 = 166 mm = 6.535 in
TEXT_WIDTH_IN = 6.535

# Colorblind-safe Okabe-Ito-derived palette with distinct grayscale luminance:
#   LOUP_PRIMARY (#004E64, L~0.28) vs ORANGE (#E69F00, L~0.66) vs
#   SKY (#56B4E9, L~0.67) vs VERMILION (#C84B00, L~0.41) vs
#   PURPLE (#882255, L~0.25) vs GREEN (#009E73, L~0.53) vs SLATE (#334155, L~0.23)
PALETTE = {
    "loup": "#004E64",       # Deep teal-navy (primary, L=0.28)
    "loup_light": "#D9EEF3", # Soft fill for LoupMD boxes/bands
    "symxl": "#E69F00",      # Okabe-Ito amber/orange (L=0.66)
    "cueq": "#56B4E9",       # Okabe-Ito sky blue (L=0.67)
    "oeq": "#CC79A7",        # Okabe-Ito reddish purple (L=0.55)
    "vermilion": "#C84B00",  # Okabe-Ito vermilion (L=0.41)
    "green": "#009E73",      # Okabe-Ito bluish green (L=0.53)
    "navy": "#162533",       # Dark ink (L=0.13)
    "slate": "#4A6070",      # Secondary text/lines (L=0.36)
    "gray_bg": "#F4F7F9",    # Subtle panel background
    "gray_border": "#B8C6D0",
    "warn_bg": "#FDF3E7",
    "warn_border": "#C84B00",
    "teal_mid": "#0A7E8C",
    "amber_bg": "#FEF7E0",
    "blue_bg": "#EBF5FB",
    "green_bg": "#E8F6F1",
    "purple_bg": "#F8EEF4",
}

ENGINE_STYLE = {
    "loupmd":        dict(label="LoupMD",            color=PALETTE["loup"],      marker="o", ls="-",  lw=1.9, ms=5.2, zorder=5),
    "symmetrix_xl":  dict(label="Symmetrix-XL",      color=PALETTE["vermilion"], marker="s", ls="--", lw=1.6, ms=4.8, zorder=4),
    "mace_cueq":     dict(label="MACE+cuEq",         color=PALETTE["cueq"],      marker="^", ls="-.", lw=1.6, ms=5.2, zorder=3),
    "mace_oeq":      dict(label="MACE+OpenEq",       color=PALETTE["oeq"],       marker="D", ls=":",  lw=1.6, ms=4.5, zorder=3),
}

TIER_STYLE = {
    "whole":          dict(label="Tier 0: Whole-Cell",       color="#004E64", marker="o"),
    "folded_plain":   dict(label="Tier 1: Folded Tiled",     color="#009E73", marker="s"),
    "device_wave":    dict(label="Tier 2: Device Wavefront", color="#56B4E9", marker="^"),
    "host_plain":     dict(label="Tier 3: Host-State",       color="#E69F00", marker="D"),
    "host_wave":      dict(label="Tier 4: Host Wavefront",   color="#C84B00", marker="P"),
}


def apply_style() -> None:
    """Apply clean publication-grade matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": PALETTE["slate"],
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "xtick.color": PALETTE["navy"],
        "ytick.color": PALETTE["navy"],
        "text.color": PALETTE["navy"],
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": PALETTE["gray_border"],
        "grid.color": "#DCE4EA",
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def panel_label(ax: plt.Axes, letter: str, x: float = -0.02, y: float = 1.04) -> None:
    """Place a crisp bold lowercase panel identifier ('a', 'b', ...)."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["loup"],
        va="bottom",
        ha="left",
    )


def thin_int(n: int | float) -> str:
    """Format integer with thin-space thousands separators for figure annotations."""
    return f"{int(round(n)):,}".replace(",", "\u2009")
