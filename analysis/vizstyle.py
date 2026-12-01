"""Shared print style for the report figures.
Machines and copy methods use fixed colors across figures, so a color means the same thing everywhere.
Thin lines, a light grid and one y-axis per chart."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# fixed entity -> color (never by rank)
COLOR = {"1 GPU": SLOT[0], "plain": SLOT[1], "chunk": SLOT[2], "peer": SLOT[3], "p2p": SLOT[4],
         "cuda2": SLOT[0], "cuda3": SLOT[1], "cuda4": SLOT[2],
         "CPU": "#8a8984"}
MARK = {"1 GPU": "o", "plain": "s", "chunk": "^", "peer": "D", "p2p": "v",
        "cuda2": "o", "cuda3": "s", "cuda4": "^", "CPU": "x"}
MACHINE = {"cuda2": "RTX 2080 Ti (Turing)", "cuda3": "TITAN V (Volta)", "cuda4": "GTX TITAN X (Maxwell)"}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.edgecolor": "#b9b8b3", "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def line(ax, x, y, key, label=None, **kw):
    ax.plot(x, y, color=COLOR[key], marker=MARK.get(key, "o"), label=label or key,
            markeredgecolor=SURFACE, markeredgewidth=0.8, **kw)
