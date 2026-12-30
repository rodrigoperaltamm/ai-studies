"""Supporting code for train_transfer.py: analysis, figures and files.

Nothing here affects the training. save_outputs() writes to the output folder:

  training.png  training and validation losses of each experiment
  features.png  what the last layer receives, with and without pretraining
  photos.png    test accuracy with fewer training photos
  history.csv   the numbers behind training.png
  results.json  settings and final results

Each figure is also saved as a PDF.
"""

import copy
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, without opening windows
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

sys.path.append(str(Path(__file__).resolve().parent.parent))  # plot_style.py is in the folder above
from plot_style import STYLE, SYMBOLS

plt.style.use(STYLE)

# The sample photos show two of the 1,000 categories that the network already knows.
SAMPLE_CATEGORIES = {"ants": "ant", "bees": "bee"}


def save_outputs(output_dir, settings, device, classes, loaders, pretrained, categories,
                 models, histories, summary, best):
    """Analyze the pretrained network and the experiments, and save every figure and number."""
    pretrained = pretrained.to(device)
    test_features, test_labels = extract_features(pretrained, loaders["test"], device)
    train_features = extract_features(pretrained, loaders["training"], device)

    original = None
    if set(classes) == set(SAMPLE_CATEGORIES):
        accuracy = original_network_accuracy(pretrained, categories, test_features, test_labels, classes)
        original = round(accuracy, 4)
        print(f"Original network, with no training on these photos: {original:.1%}")
    by_photos = accuracy_by_photos(train_features, (test_features, test_labels), len(classes))
    for row in by_photos:
        print(f"{row['photos_per_category']:4d} photos per category: {row['mean']:.1%} "
              f"({row['lowest']:.0%} to {row['highest']:.0%})")

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_training(histories, output_dir / "training.png")
    features = {"Pretrained network": test_features}
    if "scratch" in models:
        features = {"Trained from scratch": extract_features(models["scratch"], loaders["test"], device)[0], **features}
    plot_features(features, test_labels, classes, output_dir / "features.png")
    plot_photos(by_photos, output_dir / "photos.png")
    save_numbers(histories, {
        "settings": settings,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "classes": classes,
        "photos": {name: len(loader.dataset) for name, loader in loaders.items()},
        "test_photos_by_class": torch.bincount(test_labels, minlength=len(classes)).tolist(),
        "original_network_test_accuracy": original,
        "best_experiment": best,
        "experiments": summary,
        "accuracy_by_photos": by_photos,
    }, output_dir)
    print(f"Figures and numbers saved in {output_dir}")


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
@torch.no_grad()
def extract_features(model, loader, device):
    """Return what the last layer receives, 512 numbers per photo, and the labels."""
    body = copy.deepcopy(model)
    body.fc = nn.Identity()
    body.eval()
    parts = [(body(images.to(device)).cpu(), labels) for images, labels in loader]
    return torch.cat([features for features, _ in parts]), torch.cat([labels for _, labels in parts])


@torch.no_grad()
def original_network_accuracy(network, categories, features, labels, classes):
    """Accuracy of the network as it was downloaded, comparing only the scores of the known categories."""
    columns = [categories.index(SAMPLE_CATEGORIES[name]) for name in classes]
    scores = network.fc(features.to(network.fc.weight.device))[:, columns].cpu()
    return (scores.argmax(dim=1) == labels).float().mean().item()


def accuracy_by_photos(train, test, n_classes, repetitions=50):
    """Train only a last layer, with a few photos per category, drawn again at each repetition."""
    (x, y), (test_x, test_y) = train, test
    generator = torch.Generator().manual_seed(0)
    available = torch.bincount(y, minlength=n_classes).min().item()
    sizes = [size for size in (1, 2, 5, 10, 20, 50, 100) if size <= available]
    rows = []
    for size in sizes:
        accuracies = []
        for _ in range(repetitions):
            chosen = torch.cat([
                members[torch.randperm(len(members), generator=generator)[:size]]
                for members in ((y == c).nonzero().flatten() for c in range(n_classes))
            ])
            layer = nn.Linear(x.shape[1], n_classes)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=100, line_search_fn="strong_wolfe")

            def closure():
                optimizer.zero_grad()
                # The penalty on large weights gives the problem a single solution.
                loss = F.cross_entropy(layer(x[chosen]), y[chosen]) + 1e-3 * layer.weight.pow(2).sum()
                loss.backward()
                return loss

            optimizer.step(closure)
            accuracies.append((layer(test_x).argmax(dim=1) == test_y).float().mean().item())
        accuracies = torch.tensor(accuracies)
        rows.append({"photos_per_category": size, "mean": round(accuracies.mean().item(), 4),
                     "lowest": round(accuracies.min().item(), 4), "highest": round(accuracies.max().item(), 4)})
    return rows


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_training(histories, path):
    fig, axes = plt.subplots(1, len(histories), figsize=(5.0 * len(histories), 3.8), sharey=True, squeeze=False)
    for ax, (name, history) in zip(axes[0], histories.items()):
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["train_loss"] for row in history], marker=SYMBOLS[0], label="Training")
        ax.plot(epochs, [row["val_loss"] for row in history], marker=SYMBOLS[1], label="Validation")
        ax.set(title=name, xlabel="Epoch", yscale="log")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.xaxis.minorticks_off()
    axes[0][0].set_ylabel("Loss")
    axes[0][-1].legend()
    save_figure(fig, path)


def plot_features(features, labels, classes, path):
    """Draw the two directions in which the features of the test photos vary the most (PCA)."""
    fig, axes = plt.subplots(1, len(features), figsize=(5.0 * len(features), 3.8), squeeze=False)
    for ax, (title, values) in zip(axes[0], features.items()):
        centered = values - values.mean(dim=0)
        _, sizes, directions = torch.linalg.svd(centered, full_matrices=False)
        points = centered @ directions[:2].T
        share = sizes**2 / (sizes**2).sum()
        for i, name in enumerate(classes):
            ax.scatter(*points[labels == i].T, marker=SYMBOLS[i % len(SYMBOLS)], label=name)
        ax.set(title=title, xlabel=f"Component 1 ({share[0]:.0%})", ylabel=f"Component 2 ({share[1]:.0%})")
    axes[0][0].legend(handlelength=1)
    save_figure(fig, path)


def plot_photos(rows, path):
    sizes = [row["photos_per_category"] for row in rows]
    fig, ax = plt.subplots(figsize=(1.4 * 5.0, 1.2 * 3.8))
    ax.fill_between(sizes, [100 * row["lowest"] for row in rows], [100 * row["highest"] for row in rows],
                    alpha=0.15, linewidth=0, label="Lowest to highest")
    ax.plot(sizes, [100 * row["mean"] for row in rows], marker=SYMBOLS[0], label="Average")
    ax.set(xlabel="Training photos per category", ylabel="Test accuracy (%)", xscale="log")
    ax.set_xticks(sizes, sizes)
    ax.xaxis.minorticks_off()
    ax.legend(loc="lower right")
    save_figure(fig, path)


def save_figure(fig, path):
    """Save a PNG for the README and the report, and a vector PDF for LaTeX."""
    fig.savefig(path, dpi=150)
    # Without the date, the same figure always gives the same file.
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def save_numbers(histories, results, output_dir):
    rows = [row for history in histories.values() for row in history]
    with open(output_dir / "history.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
