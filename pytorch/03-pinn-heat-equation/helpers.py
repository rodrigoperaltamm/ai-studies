"""Supporting code for train_pinn.py: figures, files and a classic method to compare with.

Nothing here affects the training. save_outputs() writes to the output folder:

  points.png    the random points of one training step
  training.png  the three terms of the loss, and the error, during training
  solution.png  exact solution, PINN and the difference between them
  error.png     where the equation is not satisfied, and the error over time
  history.csv   the numbers behind training.png
  results.json  settings and final results

Each figure is also saved as a PDF, for the LaTeX report.
"""

import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, without opening windows
import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))  # plot_style.py is in the folder above
from plot_style import STYLE, SYMBOLS, add_symbols

plt.style.use(STYLE)


def save_outputs(output_dir, settings, device, model, history, points, predicted, exact, residual, seconds):
    """Save every figure and number. In the grids, rows are times and columns are positions."""
    start = time.perf_counter()
    classic = finite_differences(settings["alpha"])
    classic_seconds = time.perf_counter() - start

    pinn = {
        "training_seconds": round(seconds, 1),
        **errors(predicted, exact),
        "largest_initial_error": (predicted[0] - exact[0]).abs().max().item(),
        "largest_boundary_error": predicted[:, [0, -1]].abs().max().item(),
        "largest_residual": residual.abs().max().item(),
    }
    # The error can also be bounded without knowing the exact solution (maximum principle):
    # largest error <= largest error in the conditions + duration (1) * largest residual.
    pinn["error_bound"] = (max(pinn["largest_initial_error"], pinn["largest_boundary_error"])
                           + pinn["largest_residual"])
    baseline = {"seconds": round(classic_seconds, 3), **errors(classic, exact)}
    print(f"Largest error: {pinn['largest_error']:.4f}   Bound from the equation alone: {pinn['error_bound']:.4f}")
    print(f"Finite differences: relative error {baseline['relative_error']:.4%} in {classic_seconds:.2f}s")

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_points(points, output_dir / "points.png")
    plot_training(history, output_dir / "training.png")
    plot_solution(predicted, exact, output_dir / "solution.png")
    plot_error(residual, predicted, classic, exact, output_dir / "error.png")

    save_history(history, output_dir / "history.csv")
    save_results({
        "settings": settings,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "weights": count_parameters(model),
        "pinn": pinn,
        "finite_differences": baseline,
    }, output_dir / "results.json")
    print(f"Figures and numbers saved in {output_dir}")


# ---------------------------------------------------------- Classic method ---

def finite_differences(alpha, n=101):
    """Solve the same problem with a classic method, on the same grid.

    Explicit scheme: the temperature at the next instant comes from the current
    temperature of each point and its two neighbors. It is only stable if
    alpha * dt / dx^2 <= 1/2, so each interval of the grid is divided into smaller steps.
    """
    dx = 1 / (n - 1)
    substeps = math.ceil(alpha * dx / (0.4 * dx**2))
    ratio = alpha * (dx / substeps) / dx**2
    u = torch.sin(math.pi * torch.linspace(0, 1, n, dtype=torch.float64))
    u[0] = u[-1] = 0
    rows = [u.clone()]
    for _ in range(n - 1):
        for _ in range(substeps):
            u[1:-1] += ratio * (u[2:] - 2 * u[1:-1] + u[:-2])
        rows.append(u.clone())
    return torch.stack(rows)


# ----------------------------------------------------------------- Numbers ---

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def errors(values, exact):
    return {"relative_error": ((values - exact).norm() / exact.norm()).item(),
            "largest_error": (values - exact).abs().max().item()}


def save_history(history, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0])
        writer.writeheader()
        for row in history:
            writer.writerow({key: value if key == "step" else f"{value:.5e}" for key, value in row.items()})


def save_results(results, path):
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- Figures ---

def plot_points(points, path):
    x, t, x_initial, t_boundary = (values.detach().cpu().flatten() for values in points)
    # Each boundary point is used at both ends.
    ends = torch.cat([torch.zeros_like(t_boundary), torch.ones_like(t_boundary)])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    groups = [("Equation", t, x), ("Initial condition", torch.zeros_like(x_initial), x_initial),
              ("Boundary conditions", t_boundary.repeat(2), ends)]
    for i, (name, times, positions) in enumerate(groups):
        ax.scatter(times, positions, s=10, marker=SYMBOLS[i], label=name, clip_on=False, zorder=3)
    ax.set(xlabel="Time $t$", ylabel="Position $x$", xlim=(0, 1), ylim=(0, 1))
    ax.legend(handlelength=1, markerscale=2, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save_figure(fig, path)


def plot_training(history, path):
    steps = [row["step"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    for name in ("equation", "initial", "boundary"):
        left.plot(steps, [row[name] for row in history], label=name.capitalize())
    left.set(xlabel="Step", ylabel="Term of the loss", yscale="log")
    add_symbols(left, count=4)  # few, because the curves are noisy
    left.legend()
    right.plot(steps, [100 * row["relative_error"] for row in history])
    right.set(xlabel="Step", ylabel="Relative error (%)", yscale="log")
    save_figure(fig, path)


def plot_solution(predicted, exact, path):
    axis = torch.linspace(0, 1, len(exact))
    fig, axes = plt.subplots(2, 2, figsize=(2 * 5.0, 2 * 3.8))
    *maps, profiles = axes.flat

    # The two temperature maps share the color scale. The error has its own.
    limits = {"vmin": exact.min().item(), "vmax": exact.max().item()}
    panels = [("Exact solution", exact, limits), ("PINN", predicted, limits),
              ("Absolute error", (predicted - exact).abs(), {})]
    for ax, (title, values, scale) in zip(maps, panels):
        image = ax.imshow(values.T, origin="lower", extent=(0, 1, 0, 1), aspect="auto", **scale)
        ax.set(title=title, xlabel="Time $t$", ylabel="Position $x$")
        fig.colorbar(image, ax=ax)

    for t in (0.0, 0.25, 0.5, 1.0):
        row = round(t * (len(exact) - 1))
        line = profiles.plot(axis, exact[row], label=f"$t = {t}$")[0]
        profiles.plot(axis[::10], predicted[row][::10], "o", color=line.get_color(),
                      markerfacecolor="white", markeredgewidth=2)
    profiles.set(title="Lines: exact, points: PINN", xlabel="Position $x$", ylabel="Temperature $u$",
                 ylim=(-0.05, 1.65))
    profiles.legend(ncols=2, loc="upper center")
    save_figure(fig, path)


def plot_error(residual, predicted, classic, exact, path):
    axis = torch.linspace(0, 1, len(exact))
    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    limit = residual.abs().max().item()
    image = left.imshow(residual.T, origin="lower", extent=(0, 1, 0, 1), aspect="auto",
                        cmap="RdBu_r", vmin=-limit, vmax=limit)
    left.set(xlabel="Time $t$", ylabel="Position $x$")
    fig.colorbar(image, ax=left, label="Residual $r$")
    # The classic method is the baseline, so it comes first, in black.
    for name, values in [("Finite differences", classic), ("PINN", predicted)]:
        # The first instant is left out: there, finite differences start from the exact values.
        right.plot(axis[1:], (values - exact).abs().amax(dim=1)[1:], label=name)
    right.set(xlabel="Time $t$", ylabel="Largest absolute error", yscale="log")
    add_symbols(right)
    right.legend()
    save_figure(fig, path)


def save_figure(fig, path):
    """Save a PNG for the README and a vector PDF for the LaTeX report."""
    fig.savefig(path, dpi=150)
    # Without the date, the same figure always gives the same file.
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
