"""Colours and figure settings for every figure in analysis/. Import this instead of setting rcParams in the scripts.

Colour = data set, the same in every figure. Cool = full fault (500 mm), warm = short fault (300 mm):
    experiment, full fault   blue       experiment, short fault   magenta
    simulation, full fault   green      simulation, short fault   orange
The four pass the colour-blind check in all pairs (worst OKLab difference 10.4, protanopia; contrast on white >= 3.9).
Also: full fault = circle, short fault = square; experiment = filled marker, simulation = open marker.
Shades of one colour (RAMP, dark to light) are for gauges or tests of one data set only. Black and grey: annotations.
Sizes follow Nature: 89 or 183 mm wide, at most 247 mm high, Arial 5-7 pt (matplotlib finds no bold Helvetica on macOS), bold 8 pt panel letters, lines 0.25-1 pt.
"""
import sys
import matplotlib as mpl
if "ipykernel" not in sys.modules:      # keep the inline figures of a notebook
    mpl.use("Agg")
import matplotlib.pyplot as plt

COL = {("exp", "full"): "#1b64be", ("sim", "full"): "#189164", ("exp", "short"): "#9b2778", ("sim", "short"): "#dd530e"}
RAMP = {("exp", "full"): ("#0c3a78", "#1b64be", "#6fa3e3", "#a3c5ef", "#c9ddf6"), ("sim", "full"): ("#0a4a32", "#12704c", "#189164", "#5cb895", "#9ad4bd"),
        ("exp", "short"): ("#561240", "#7a1c5e", "#9b2778", "#c06aa5", "#dea9ce"), ("sim", "short"): ("#6e2604", "#a53c08", "#dd530e", "#ec8350", "#f4ad8a", "#f9cfb9")}
MARK = {"full": "o", "short": "s"}
INK, MUTED, RULE = "#191919", "#666666", "#c4c4c0"
MM = 1 / 25.4; ONE, TWO = 89 * MM, 183 * MM

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.default": "regular", "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "legend.title_fontsize": 6, "legend.frameon": False,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "lines.markersize": 3.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})


def marker(source, fault, ms=3.5, mew=0.8):
    """Marker keywords of a data set: filled for an experiment, open for a simulation."""
    c = COL[source, fault]
    return dict(marker=MARK[fault], ms=ms, color=c, mec=c, mfc=c if source == "exp" else "white", mew=mew)


def letters(axes, dx=-0.16, dy=1.03):
    for a, c in zip(axes, "abcdefghijkl"):
        a.text(dx, dy, c, transform=a.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, stem):
    fig.savefig(f"{stem}.png"); fig.savefig(f"{stem}.pdf"); plt.close(fig)


def panels(rows):
    """Standard layout: two columns, every panel the same size (183 mm wide, 62 mm per row)."""
    return plt.subplots(rows, 2, figsize=(TWO, (62 * rows + 4) * MM), constrained_layout=True, squeeze=False)


def key(a, items, **k):
    """Standard legend, from (label, colour, line style or None, marker or None, filled marker)."""
    from matplotlib.lines import Line2D
    legend = a.legend(handles=[Line2D([], [], color=c, ls=l or "none", lw=1, marker=m, ms=3.5, mec=c, mfc=c if fill else "white", mew=0.8, label=s) for s, c, l, m, fill in items],
             **(dict(handlelength=2.2, labelspacing=0.35, borderaxespad=0.2, columnspacing=1.2) | k))
    legend.set_in_layout(False)      # a wide legend must not shrink the panel
