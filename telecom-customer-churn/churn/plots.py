"""Matplotlib style for exported figures and the demo."""
import matplotlib.pyplot as plt

TEAL = "#087f75"
NAVY = "#21354b"
ORANGE = "#bf5524"
PALETTE = (NAVY, TEAL, ORANGE, "#6f5ba7", "#3470a7")
STYLE = {
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelcolor": NAVY, "text.color": NAVY, "xtick.color": NAVY,
    "ytick.color": NAVY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b7c2cd", "grid.color": "#dbe2e9",
}


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
