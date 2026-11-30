"""House plot style, kept in one place so every figure matches the site."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

BACKGROUND = "#F4F5F7"
PANEL = "#FFFFFF"
BLUE = "#1A6FD4"
GREEN = "#467F40"
INK = "#1F2937"
GREY = "#9CA3AF"
AMBER = "#B8860B"
RED = "#B03030"
MUTED = "#6B7280"

FIGURES = Path(__file__).resolve().parent / "figures"
SIZE_INCHES = (6.6, 3.96)


def apply() -> None:
    """Apply the house style to every subsequent figure."""
    mpl.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BACKGROUND,
            "axes.edgecolor": GREY,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.8,
            "figure.figsize": SIZE_INCHES,
            "figure.dpi": 100,
        }
    )
