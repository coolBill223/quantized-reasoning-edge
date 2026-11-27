"""Shared figure style for the paper figures: IEEE two-column (single column 3.5 in), 8 pt serif (STIX ~ Times),
fixed categorical order (dataviz reference palette, light mode: slots 1-3 validated all-pairs, 1-8 adjacent)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W = 3.5                       # IEEE single column, inches
PAGE_W = 7.16                     # IEEE double column (figure*), inches
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
# entity -> color, fixed everywhere (color follows the entity, not its rank)
PREC = {"BF16": BLUE, "W4": ORANGE, "W3": AQUA}            # BF16 / Q4_K_M~GPTQ-W4 / Q3_K_M~GPTQ-W3
MODE = {"MAXN_SUPER": BLUE, "25W": ORANGE, "15W": AQUA, "10W": YELLOW}
MODEL = {"1.5B": ORANGE, "7B": VIOLET}                     # 1.5B is Q4_K_M (W4) in every model comparison

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.2, "lines.markersize": 4,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"saved fig/{name}.pdf/.png")
