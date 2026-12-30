"""Look of the figures, shared by the helpers.py of all the exercises.

    plt.style.use(STYLE)

The settings (fonts, colors, lines) are in plot_style.mplstyle. They use Arial;
on a computer without it, the text falls back to DejaVu Sans.
"""

from pathlib import Path

STYLE = Path(__file__).with_suffix(".mplstyle")

SYMBOLS = ["o", "s", "^", "D", "v", "P"]


def add_symbols(ax, count=8):
    """Put a different symbol on each line, about `count` per line. Call it before ax.legend().

    Points plotted without a line, and lines that already have a symbol, are left as they are.
    """
    lines = [line for line in ax.lines
             if line.get_linestyle() != "None" and line.get_marker() == "None" and line.get_transform() == ax.transData]
    for i, line in enumerate(lines):
        # Each line starts at a different place, so that symbols of close lines do not overlap.
        start = 0.02 + (i % 3) / (3 * count)
        line.set(marker=SYMBOLS[i % len(SYMBOLS)], markevery=(start, 1 / count),
                 markeredgecolor="white", markeredgewidth=0.8)
