"""Supporting code for tensors.ipynb: the two figures.

Each function draws a figure, which the notebook shows, and saves it as a PNG
in the output folder, for the README:

  matmul_time.png  time of a matrix product against its size, on CPU and GPU
  line_fit.png     data with the fitted line, and how far the loss is from its
                   minimum after each update
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent.parent))  # plot_style.py is in the folder above
from plot_style import STYLE, SYMBOLS

plt.style.use(STYLE)

OUTPUT_DIR = Path(__file__).parent / "output"


def plot_matmul_time(sizes, times):
    """times maps the name of each device to one time per size, in seconds."""
    fig, ax = plt.subplots()
    for symbol, (device, seconds) in zip(SYMBOLS, times.items()):
        ax.plot(sizes, [1000 * value for value in seconds], marker=symbol, label=device)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set(xlabel="Matrix size $n$", ylabel="Time of one product (ms)")
    ax.legend()
    save_figure(fig, "matmul_time.png")


def plot_line_fit(x, y, slope, intercept, losses, best_loss):
    """losses maps the name of each method to its loss after each update."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))

    left.plot(x, y, "o", color="black", markerfacecolor="white", markersize=4, label="Data")
    ends = [x.min().item(), x.max().item()]
    left.plot(ends, [slope * value + intercept for value in ends], color="C1", linestyle="-", label="Fitted line")
    left.set(xlabel="$x$", ylabel="$y$")
    left.legend()

    for name, values in losses.items():
        right.plot(range(1, len(values) + 1), [value - best_loss for value in values],
                   linestyle="-", label=name)  # dashes are hard to follow in a curve that oscillates
    right.set_yscale("log")
    # Below 1e-6 the difference is only the rounding error of float32.
    right.set(xlabel="Update", ylabel="Loss above the minimum", ylim=(1e-6, 10))
    right.legend()
    save_figure(fig, "line_fit.png")


def save_figure(fig, name):
    # The figure stays open, so the notebook shows it at the end of the cell.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / name, dpi=150)
