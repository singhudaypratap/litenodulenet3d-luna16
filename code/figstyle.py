"""Shared figure style for the paper: one palette, thin marks, text in ink colours, vector PDF plus 600 dpi PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
COL = dict(supervised=GRAY, pl_balanced=ORANGE, pl_prevalence=BLUE, oracle=INK)
NAME = dict(
    supervised="Supervised (reference)",
    pl_balanced="Balanced top-K",
    pl_threshold="Fixed threshold",
    pl_prevalence="Prevalence-matched",
    mean_teacher="Mean Teacher",
    fixmatch="FixMatch",
    oracle="True labels (ceiling)",
)
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
    }
)


def save(fig, path):
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=600)
    fig.savefig(path + "_look.png", dpi=170)
    plt.close(fig)
