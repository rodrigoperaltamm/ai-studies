"""Supporting code for train_mnist.py: figures and files.

Nothing here affects the training. save_outputs() writes to the output folder:

  samples.png      images of each digit, as the network receives them
  training.png     losses and accuracy after each epoch
  predictions.png  probabilities given to easy and to difficult images
  confusion.png    which digits are mistaken for which
  mistakes.png     the wrong predictions the network was most sure about
  weights.png      what some of the hidden units look for
  history.csv      the numbers behind training.png
  results.json     settings and final results

Each figure is also saved as a PDF, for the LaTeX report.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, without opening windows
import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))  # plot_style.py is in the folder above
from plot_style import STYLE, SYMBOLS

plt.style.use(STYLE)


def save_outputs(output_dir, settings, device, model, history, test, logits, test_loss, test_accuracy):
    """Save every figure and number. The scores (logits) must be in the order of the test dataset."""
    matrix = confusion_matrix(test.targets, logits.argmax(dim=1))
    by_digit = (matrix.diag() / matrix.sum(dim=1)).tolist()
    print("Test accuracy by digit:  " + "  ".join(f"{digit}: {value:.1%}" for digit, value in enumerate(by_digit)))

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_samples(test.data, test.targets, output_dir / "samples.png")
    plot_training(history, output_dir / "training.png")
    plot_predictions(test.data, test.targets, logits, output_dir / "predictions.png")
    plot_confusion(matrix, output_dir / "confusion.png")
    plot_mistakes(test.data, test.targets, logits, output_dir / "mistakes.png")
    plot_weights(model, output_dir / "weights.png")

    save_history(history, output_dir / "history.csv")
    save_results({
        "settings": settings,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "weights": count_parameters(model),
        "test_loss": round(test_loss, 5),
        "test_accuracy": test_accuracy,
        "test_accuracy_by_digit": [round(value, 4) for value in by_digit],
        "confusion_matrix": matrix.tolist(),
    }, output_dir / "results.json")
    print(f"Figures and numbers saved in {output_dir}")


# ----------------------------------------------------------------- Numbers ---

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def confusion_matrix(labels, predictions, n_classes=10):
    """Count the images of each class (row) that received each prediction (column)."""
    return torch.bincount(labels * n_classes + predictions, minlength=n_classes**2).reshape(n_classes, n_classes)


def save_history(history, path):
    decimals = {"train_loss": 5, "val_loss": 5, "val_accuracy": 5, "seconds": 1}
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0])
        writer.writeheader()
        for row in history:
            writer.writerow({key: round(value, decimals.get(key)) for key, value in row.items()})


def save_results(results, path):
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- Figures ---

def plot_samples(images, labels, path, rows=4):
    """Show the first images of each digit, one digit per column."""
    fig, axes = plt.subplots(rows, 10, figsize=(12, 1.25 * rows))
    for digit in range(10):
        for ax, i in zip(axes[:, digit], (labels == digit).nonzero().flatten().tolist()):
            ax.imshow(images[i], cmap="gray_r")
            ax.axis("off")
    save_figure(fig, path)


def plot_training(history, path):
    epochs = [row["epoch"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    left.plot(epochs, [row["train_loss"] for row in history], marker=SYMBOLS[0], label="Training")
    left.plot(epochs, [row["val_loss"] for row in history], marker=SYMBOLS[1], label="Validation")
    left.set(xlabel="Epoch", ylabel="Loss")
    left.legend()
    # The same color and symbol as the validation loss.
    right.plot(epochs, [100 * row["val_accuracy"] for row in history], color="C1", marker=SYMBOLS[1])
    right.set(xlabel="Epoch", ylabel="Validation accuracy (%)")
    for ax in (left, right):
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.xaxis.minorticks_off()
    save_figure(fig, path)


def plot_predictions(images, labels, logits, path):
    """Show the first 6 images and the 6 with the lowest confidence, with the probability of each digit."""
    probabilities = logits.softmax(dim=1)
    confidence, predictions = probabilities.max(dim=1)
    chosen = [list(range(6)), confidence.argsort()[:6].tolist()]
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.5), height_ratios=[1.3, 1, 1.3, 1])
    for row, indices in enumerate(chosen):
        for column, i in enumerate(indices):
            image, bars = axes[2 * row, column], axes[2 * row + 1, column]
            image.imshow(images[i], cmap="gray_r")
            image.axis("off")
            image.set_title(f"correct: {labels[i]}\npredicted: {predictions[i]} ({confidence[i]:.1%})", fontsize="x-small")
            # Black marks the correct digit.
            colors = ["black" if digit == labels[i] else "C1" for digit in range(10)]
            bars.bar(range(10), probabilities[i], color=colors)
            bars.set(ylim=(0, 1), xticks=range(10), yticks=[0, 0.5, 1])
            bars.tick_params(which="both", labelsize="xx-small", top=False, right=False, bottom=False)
            bars.minorticks_off()
            if column == 0:
                bars.set_ylabel("Probability", fontsize="x-small")
            else:
                bars.set_yticklabels([])
    save_figure(fig, path)


def plot_confusion(matrix, path):
    """Color only the mistakes: the correct answers are so many that they would hide them."""
    mistakes = matrix.clone().fill_diagonal_(0)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.imshow(mistakes)
    for i in range(10):
        for j in range(10):
            bright = mistakes[i, j] > 0.6 * mistakes.max()
            ax.text(j, i, matrix[i, j].item(), ha="center", va="center", fontsize="x-small",
                    color="black" if bright else "white", fontweight="bold" if i == j else "normal")
    ax.set(title="Test images (color: mistakes only)", xlabel="Predicted digit", ylabel="Correct digit",
           xticks=range(10), yticks=range(10))
    ax.tick_params(which="both", length=0)
    save_figure(fig, path)


def plot_mistakes(images, labels, logits, path):
    """Show the 12 wrong predictions with the highest probability."""
    confidence, predictions = logits.softmax(dim=1).max(dim=1)
    wrong = (predictions != labels).nonzero().flatten()
    worst = wrong[confidence[wrong].argsort(descending=True)][:12]
    fig, axes = plt.subplots(2, 6, figsize=(12, 5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, worst.tolist()):
        ax.imshow(images[i], cmap="gray_r")
        ax.set_title(f"correct: {labels[i]}\npredicted: {predictions[i]} ({confidence[i]:.1%})", fontsize="x-small")
    save_figure(fig, path)


def plot_weights(model, path):
    """Draw the weights of the first 16 hidden units as images, one weight per pixel."""
    weights = model.layers[1].weight.detach().cpu()[:16].reshape(-1, 28, 28)
    limit = weights.abs().max().item()
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
    for ax, unit in zip(axes.flat, weights):
        image = ax.imshow(unit, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.axis("off")
    fig.colorbar(image, ax=axes, label="Weight")
    save_figure(fig, path)


def save_figure(fig, path):
    """Save a PNG for the README and a vector PDF for the LaTeX report."""
    fig.savefig(path, dpi=150)
    # Without the date, the same figure always gives the same file.
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
