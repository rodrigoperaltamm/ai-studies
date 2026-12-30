"""Supporting code for train_cifar10.py: figures and files.

Nothing here affects the training. save_outputs() writes to the output folder:

  samples.png       images of each class
  augmentation.png  different versions of the same training images
  losses.png        training and validation losses of each experiment
  accuracy.png      validation accuracy after each epoch
  classes.png       test accuracy for each class
  history.csv       the numbers behind losses.png and accuracy.png
  results.json      settings and final results

and, for the last experiment only:

  predictions.png   probabilities given to easy and to difficult images
  confusion.png     which classes are mistaken for which
  mistakes.png      the wrong predictions the network was most sure about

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
from plot_style import STYLE, SYMBOLS, add_symbols

plt.style.use(STYLE)


def save_outputs(output_dir, settings, device, runs, test, classes, augmented):
    """Save every figure and number. The scores (logits) must be in the order of the test images."""
    images, labels = (tensor.cpu() for tensor in test)
    histories = {name: run["history"] for name, run in runs.items()}
    matrices = {name: confusion_matrix(labels, run["logits"].argmax(dim=1)) for name, run in runs.items()}
    last = list(runs)[-1]

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_samples(images, labels, classes, output_dir / "samples.png")
    plot_augmentation(augmented.cpu(), output_dir / "augmentation.png")
    plot_losses(histories, output_dir / "losses.png")
    plot_accuracy(histories, output_dir / "accuracy.png")
    plot_classes(matrices, classes, output_dir / "classes.png")
    plot_predictions(images, labels, runs[last]["logits"], classes, output_dir / "predictions.png")
    plot_confusion(matrices[last], classes, output_dir / "confusion.png")
    plot_mistakes(images, labels, runs[last]["logits"], classes, output_dir / "mistakes.png")

    save_history(histories, output_dir / "history.csv")
    save_results({
        "settings": settings,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "classes": classes,
        "experiments": {name: {
            "parameters": run["parameters"],
            "training_seconds": round(sum(row["seconds"] for row in run["history"])),
            "train_loss": round(run["train_loss"], 5),
            "train_accuracy": round(run["train_accuracy"], 5),
            "test_loss": round(run["test_loss"], 5),
            "test_accuracy": run["test_accuracy"],
            "test_accuracy_by_class": [round(value, 4) for value in class_accuracy(matrices[name])],
            "confusion_matrix": matrices[name].tolist(),
        } for name, run in runs.items()},
    }, output_dir / "results.json")
    print(f"\nFigures and numbers saved in {output_dir}")


# ----------------------------------------------------------------- Numbers ---

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def confusion_matrix(labels, predictions, n_classes=10):
    """Count the images of each class (row) that received each prediction (column)."""
    return torch.bincount(labels * n_classes + predictions, minlength=n_classes**2).reshape(n_classes, n_classes)


def class_accuracy(matrix):
    return (matrix.diag() / matrix.sum(dim=1)).tolist()


def save_history(histories, path):
    decimals = {"train_loss": 5, "val_loss": 5, "val_accuracy": 5, "seconds": 1}
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "epoch", *decimals])
        for name, history in histories.items():
            for row in history:
                writer.writerow([name, row["epoch"], *(round(row[key], n) for key, n in decimals.items())])


def save_results(results, path):
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- Figures ---

def show_image(ax, image):
    ax.imshow(image.permute(1, 2, 0))  # matplotlib expects the color last
    ax.axis("off")


def plot_samples(images, labels, classes, path, rows=4):
    """Show the first images of each class, one class per column."""
    fig, axes = plt.subplots(rows, 10, figsize=(12, 1.25 * rows + 0.3))
    for column, name in enumerate(classes):
        for ax, i in zip(axes[:, column], (labels == column).nonzero().flatten().tolist()):
            show_image(ax, images[i])
        axes[0, column].set_title(name, fontsize="x-small")
    save_figure(fig, path)


def plot_augmentation(versions, path):
    """Show one image per row: the original first, then its random versions."""
    rows, columns = versions.shape[:2]
    fig, axes = plt.subplots(rows, columns, figsize=(12, 1.5 * rows + 0.3))
    for row in range(rows):
        for column in range(columns):
            show_image(axes[row, column], versions[row, column])
    axes[0, 0].set_title("original", fontsize="x-small")
    save_figure(fig, path)


def plot_losses(histories, path):
    fig, axes = plt.subplots(1, len(histories), figsize=(5.0 * len(histories), 3.8), sharey=True, squeeze=False)
    for ax, (name, history) in zip(axes[0], histories.items()):
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["train_loss"] for row in history], label="Training")
        ax.plot(epochs, [row["val_loss"] for row in history], label="Validation")
        ax.set(title=name, xlabel="Epoch")
        integer_epochs(ax)
        add_symbols(ax)
    axes[0][0].set_ylabel("Loss")
    axes[0][-1].legend()
    save_figure(fig, path)


def plot_accuracy(histories, path):
    fig, ax = plt.subplots(figsize=(1.4 * 5.0, 1.2 * 3.8))
    for name, history in histories.items():
        ax.plot([row["epoch"] for row in history], [100 * row["val_accuracy"] for row in history], label=name)
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)")
    integer_epochs(ax)
    add_symbols(ax)
    ax.legend()
    save_figure(fig, path)


def integer_epochs(ax):
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.xaxis.minorticks_off()


def plot_classes(matrices, classes, path):
    """Show the test accuracy for each class, sorted by the last experiment."""
    accuracies = {name: 100 * torch.tensor(class_accuracy(matrix)) for name, matrix in matrices.items()}
    order = list(accuracies.values())[-1].argsort()
    fig, ax = plt.subplots(figsize=(1.5 * 5.0, 1.4 * 3.8))
    for symbol, (name, accuracy) in zip(SYMBOLS, accuracies.items()):
        ax.plot(accuracy[order], range(len(classes)), symbol, label=name)
    ax.set(xlabel="Test accuracy (%)", yticks=range(len(classes)), yticklabels=[classes[i] for i in order])
    ax.yaxis.minorticks_off()
    ax.legend(loc="upper left", handlelength=1)
    save_figure(fig, path)


def plot_predictions(images, labels, logits, classes, path):
    """Show the first 6 images and the 6 with the lowest confidence, with the probability of each class."""
    probabilities = logits.softmax(dim=1)
    confidence, predictions = probabilities.max(dim=1)
    chosen = [list(range(6)), confidence.argsort()[:6].tolist()]
    fig, axes = plt.subplots(4, 6, figsize=(12, 10), height_ratios=[1.1, 1, 1.1, 1])
    for row, indices in enumerate(chosen):
        for column, i in enumerate(indices):
            image, bars = axes[2 * row, column], axes[2 * row + 1, column]
            show_image(image, images[i])
            image.set_title(prediction_title(classes, labels[i], predictions[i], confidence[i]), fontsize="x-small")
            # Black marks the correct class.
            colors = ["black" if c == labels[i] else "C1" for c in range(len(classes))]
            bars.barh(range(len(classes)), probabilities[i], color=colors)
            bars.set(xlim=(0, 1), xticks=[0, 0.5, 1], yticks=range(len(classes)))
            bars.set_yticklabels(classes if column == 0 else [])
            bars.invert_yaxis()
            bars.tick_params(which="both", labelsize="xx-small", top=False, right=False, left=False)
            bars.minorticks_off()
            bars.set_xlabel("Probability", fontsize="x-small")
    save_figure(fig, path)


def plot_confusion(matrix, classes, path):
    """Color only the mistakes: the correct answers are so many that they would hide them."""
    mistakes = matrix.clone().fill_diagonal_(0)
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.imshow(mistakes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            bright = mistakes[i, j] > 0.6 * mistakes.max()
            ax.text(j, i, matrix[i, j].item(), ha="center", va="center", fontsize="x-small",
                    color="black" if bright else "white", fontweight="bold" if i == j else "normal")
    ax.set(title="Test images (color: mistakes only)", xlabel="Predicted class", ylabel="Correct class",
           yticks=range(len(classes)), yticklabels=classes)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.tick_params(which="both", length=0)
    save_figure(fig, path)


def plot_mistakes(images, labels, logits, classes, path):
    """Show the 12 wrong predictions with the highest probability."""
    confidence, predictions = logits.softmax(dim=1).max(dim=1)
    wrong = (predictions != labels).nonzero().flatten()
    worst = wrong[confidence[wrong].argsort(descending=True)][:12]
    fig, axes = plt.subplots(2, 6, figsize=(12, 5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, worst.tolist()):
        show_image(ax, images[i])
        ax.set_title(prediction_title(classes, labels[i], predictions[i], confidence[i]), fontsize="x-small")
    save_figure(fig, path)


def prediction_title(classes, label, prediction, confidence):
    return f"correct: {classes[label]}\n{classes[prediction]} ({confidence:.1%})"


def save_figure(fig, path):
    """Save a PNG for the README and a vector PDF for the LaTeX report."""
    fig.savefig(path, dpi=150)
    # Without the date, the same figure always gives the same file.
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
