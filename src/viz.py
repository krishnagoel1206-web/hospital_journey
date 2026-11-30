"""Shared matplotlib style for the PNG figures (small final results only).

Palette: validated reference categorical palette, fixed slot order (never cycled); a single
blue ramp for magnitudes. Thin marks, recessive grid/axes, text in neutral inks, a legend for
>= 2 series.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ)
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

# fixed entity -> colour mapping so a model keeps its colour in every chart
MODEL_COLORS = {"LogisticRegression": SERIES[0], "DecisionTree": SERIES[1],
                "RandomForest": SERIES[2], "GBT": SERIES[3]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
    "legend.fontsize": 9, "font.size": 10, "text.color": TEXT,
})


def bar_kwargs(color=SERIES[0]):
    # 2px surface gap between adjacent bars
    return {"color": color, "edgecolor": SURFACE, "linewidth": 2}


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
