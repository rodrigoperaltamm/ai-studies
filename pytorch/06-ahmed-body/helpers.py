"""Supporting code for train_ahmed.py: figures and files.

Nothing here affects the training. save_outputs() writes to the output folder:

  shapes.png       side view of some training cars, from the lowest to the highest drag
  data.png         drag and lift of the training cars, by slant angle
  training.png     losses after each epoch
  predictions.png  predicted and simulated values of the test cars
  errors.png       error of each test car, by slant angle
  slant_sweep.png  predictions for the original body, changing only the slant angle
  history.csv      the numbers behind training.png
  results.json     settings and final results

Each figure is also saved as a PDF, for a LaTeX report.
"""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, without opening windows
import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))  # plot_style.py is in the folder above
from plot_style import STYLE, SYMBOLS

plt.style.use(STYLE)

ANGLE = 5  # position of the slant angle in the inputs
LABELS = ["Drag coefficient $C_d$", "Lift coefficient $C_l$"]
GROUPS = [(0, 25), (25, 40), (40, 90)]  # slant angles, in degrees

# The original body, with a slant of 25 degrees, in the order of the inputs.
ORIGINAL_BODY = [1044.0, 288.0, 389.0, 200.0, 222.0, 25.0]
# Its Cd and Cl in Table 1 of Ashton et al. (2024): simulation with the mesh of
# the dataset, and wind tunnel experiment by Meile et al. (2011).
REFERENCES = {"Simulation": (0.285, 0.343), "Experiment": (0.299, 0.345)}


def save_outputs(output_dir, settings, device, model, data, histories, results, predictions, predict, seconds):
    """Save every figure and number. The predictions are [network, test car, coefficient]."""
    train_x, train_y = data["train"]
    test_x, test_y = data["test"]
    average = predictions.mean(dim=0)
    original = predict(torch.tensor([ORIGINAL_BODY]))[:, 0]
    groups = errors_by_angle(test_x[:, ANGLE], average - test_y)

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_shapes(train_x, train_y, output_dir / "shapes.png")
    plot_data(train_x, train_y, output_dir / "data.png")
    plot_training(histories, output_dir / "training.png")
    plot_predictions(average, test_y, output_dir / "predictions.png")
    plot_errors(test_x[:, ANGLE], average - test_y, output_dir / "errors.png")
    plot_slant_sweep(predict, output_dir / "slant_sweep.png")

    save_history([row for history in histories for row in history], output_dir / "history.csv")
    networks = torch.tensor([[row["mae"], row["rmse"], row["r2"]]
                             for name, row in results.items() if name.startswith("network")])
    save_results({
        "settings": settings,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "weights": count_parameters(model),
        "cars": {part: len(x) for part, (x, _) in data.items()},
        "seconds": round(seconds, 1),
        "best_epochs": [min(history, key=lambda row: row["val_loss"])["epoch"] for history in histories],
        "test": {name: rounded(row) for name, row in results.items()},
        "test_networks_mean": rounded(dict(zip(("mae", "rmse", "r2"), networks.mean(dim=0).tolist()))),
        "test_networks_lowest": rounded(dict(zip(("mae", "rmse", "r2"), networks.amin(dim=0).tolist()))),
        "test_networks_highest": rounded(dict(zip(("mae", "rmse", "r2"), networks.amax(dim=0).tolist()))),
        "test_mae_by_angle": groups,
        "original_body": {"networks": [[round(value, 4) for value in row] for row in original.tolist()],
                          "average": [round(value, 4) for value in original.mean(dim=0).tolist()],
                          **{name.lower(): values for name, values in REFERENCES.items()}},
    }, output_dir / "results.json")
    print(f"Figures and numbers saved in {output_dir}")


# ----------------------------------------------------------------- Numbers ---

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def rounded(row):
    return {name: [round(value, 4) for value in values] for name, values in row.items()}


def errors_by_angle(angles, errors):
    """Mean absolute error of the test cars in each range of slant angles."""
    rows = []
    for low, high in GROUPS:
        group = (angles >= low) & (angles < high)
        rows.append({"from": low, "to": high, "cars": int(group.sum()),
                     "mae": [round(value, 4) for value in errors[group].abs().mean(dim=0).tolist()]})
    return rows


def save_history(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(value, 5) for key, value in row.items()})


def save_results(results, path):
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- Figures ---

def side_view(shape, clearance=50.0):
    """Outline of a car seen from the side, in mm. The air comes from the left."""
    length, height, _, diameter, slant, angle = shape
    radius, angle = diameter / 2, math.radians(angle)
    steps = [math.radians(degrees) for degrees in range(0, 91, 5)]
    points = [(radius - radius * math.sin(a), radius - radius * math.cos(a)) for a in steps]  # lower edge
    points += [(radius - radius * math.cos(a), height - radius + radius * math.sin(a)) for a in steps]  # upper edge
    points += [(length - slant * math.cos(angle), height), (length, height - slant * math.sin(angle)), (length, 0.0)]
    return [x for x, _ in points], [clearance + z for _, z in points]


def plot_shapes(shapes, coefficients, path, count=6):
    order = coefficients[:, 0].argsort()
    chosen = order[torch.linspace(0, len(order) - 1, count).long()].tolist()
    fig, axes = plt.subplots(2, count // 2, figsize=(5.0 * count // 2, 4.2), sharex=True, sharey=True)
    for ax, i in zip(axes.flat, chosen):
        ax.fill(*side_view(shapes[i].tolist()), facecolor="0.85", edgecolor="black", linewidth=2)
        ax.axhline(0, color="black", linewidth=2, linestyle="-")
        ax.set_title(f"$C_d$ = {coefficients[i, 0]:.3f}, slant {shapes[i, ANGLE]:.0f}°")
        ax.set(aspect="equal", xlim=(-50, 1250), ylim=(-20, 400))
        ax.axis("off")
    save_figure(fig, path)


def plot_data(shapes, coefficients, path):
    fig, axes = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    for i, ax in enumerate(axes):
        ax.scatter(shapes[:, ANGLE], coefficients[:, i], s=22, alpha=0.6, linewidth=0)
        ax.set(xlabel="Slant angle (°)", ylabel=LABELS[i])
    save_figure(fig, path)


def plot_training(histories, path):
    """The line is the median of the networks, and the band goes from the lowest to the highest."""
    fig, ax = plt.subplots(figsize=(1.4 * 5.0, 1.2 * 3.8))
    epochs = [row["epoch"] for row in histories[0]]
    for i, (key, label) in enumerate((("train_loss", "Training"), ("val_loss", "Validation"))):
        losses = torch.tensor([[row[key] for row in history] for history in histories])
        ax.fill_between(epochs, losses.amin(dim=0), losses.amax(dim=0), color=f"C{i}", alpha=0.15, linewidth=0)
        ax.plot(epochs, losses.median(dim=0).values, color=f"C{i}", linewidth=2, label=label)
    ax.set(xlabel="Epoch", ylabel="Loss", yscale="log")
    ax.legend()
    save_figure(fig, path)


def plot_predictions(predictions, targets, path):
    fig, axes = plt.subplots(1, 2, figsize=(2 * 5.0, 4.6))
    for i, ax in enumerate(axes):
        values = torch.cat([predictions[:, i], targets[:, i]])
        margin = 0.06 * (values.max() - values.min())
        limits = (float(values.min() - margin), float(values.max() + margin))
        ax.plot(limits, limits, color="0.5", linewidth=1.5, linestyle="-", label="Perfect prediction")
        ax.scatter(targets[:, i], predictions[:, i], s=40, color="C1", alpha=0.7, linewidth=0, label="Test car")
        ax.set(title=LABELS[i], xlabel="Simulation", ylabel="Network", xlim=limits, ylim=limits, aspect="equal")
    axes[0].legend(handlelength=1.5)
    save_figure(fig, path)


def plot_errors(angles, errors, path):
    fig, axes = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    for i, ax in enumerate(axes):
        ax.axhline(0, color="0.5", linewidth=1.5, linestyle="-")
        ax.scatter(angles, errors[:, i], s=40, color="C1", alpha=0.7, linewidth=0)
        ax.set(xlabel="Slant angle (°)", ylabel=f"Error of ${'C_d' if i == 0 else 'C_l'}$")
    save_figure(fig, path)


def plot_slant_sweep(predict, path):
    angles = torch.linspace(8, 65, 229)
    shapes = torch.tensor([ORIGINAL_BODY]).repeat(len(angles), 1)
    shapes[:, ANGLE] = angles
    predictions = predict(shapes)
    fig, axes = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    for i, ax in enumerate(axes):
        values = predictions[:, :, i]
        ax.fill_between(angles, values.amin(dim=0), values.amax(dim=0), alpha=0.15, linewidth=0)
        ax.plot(angles, values.mean(dim=0), label="Networks")
        for j, (name, reference) in enumerate(REFERENCES.items(), start=1):
            ax.plot(ORIGINAL_BODY[ANGLE], reference[i], color=f"C{j}", marker=SYMBOLS[j], linestyle="none", label=name)
        ax.set(xlabel="Slant angle (°)", ylabel=LABELS[i])
    axes[1].legend(handlelength=1.5)
    save_figure(fig, path)


def save_figure(fig, path):
    """Save a PNG for the README and a vector PDF for a LaTeX report."""
    fig.savefig(path, dpi=150)
    # Without the date, the same figure always gives the same file.
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
