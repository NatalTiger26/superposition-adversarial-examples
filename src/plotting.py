"""Shared figure style, so every figure in results/ looks the same.

Colours come from a colour-blind-checked palette: up to three series use
SERIES[0:3] (blue, orange, aqua), which stay distinguishable for common
colour-vision deficiencies. Signed quantities (like W^T W) use a blue-to-red
diverging map with a neutral grey at zero.
"""

import matplotlib

matplotlib.use("Agg")  # write files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

# Blue (negative) -> grey (zero) -> red (positive).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a8302f"])
# One hue, light (low) -> dark (high), for magnitudes.
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#86b6ef", "#2a78d6", "#0d366b"])


def setup_style():
    """Set matplotlib defaults: light surface, thin lines, recessive grid and axes."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "font.size": 10,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save(fig, path):
    """Save a figure to `path` (parent folders must exist) and close it."""
    fig.savefig(path)
    plt.close(fig)
