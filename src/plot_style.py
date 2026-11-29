"""Shared matplotlib style for every figure in the notebooks and reports."""

from pathlib import Path

import matplotlib.pyplot as plt

FIGURE_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"

# Categorical order is fixed: series 1 is always blue, series 2 always orange, and so on.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = "Blues"
TEXT = "#191919"
MUTED = "#666666"


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "lines.linewidth": 2,
        "font.size": 10,
    })
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIGURE_DIR / f"{name}.png")
