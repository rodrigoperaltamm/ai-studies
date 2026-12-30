"""Classify photos with few examples, using a ResNet-18 already trained on ImageNet.

Three experiments run one after the other:

  scratch      the same network, starting from random weights (for comparison)
  features     pretrained network, training only the new last layer
  fine-tuning  pretrained network, training every layer with a small learning rate

By default it uses a small public set of ant and bee photos. To use your own,
create one folder per category and pass the folder that contains them:

    my_photos/cat/*.jpg
    my_photos/dog/*.jpg

The figures and numbers are saved in the output folder by helpers.py. With your own
photos, they go next to the saved model instead, outside the repository.

Run:  python train_transfer.py
      python train_transfer.py --photos-dir C:/path/to/my_photos
"""

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.models import ResNet18_Weights, resnet18

import helpers

DEFAULT_DATA_DIR = Path.home() / ".cache" / "ai_studies"
OUTPUT_DIR = Path(__file__).parent / "output"
SAMPLE_URL = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
EXPERIMENTS = ["scratch", "features", "fine-tuning"]

# The images must be prepared exactly as they were when the network was first trained.
WEIGHTS = ResNet18_Weights.DEFAULT
EVAL_TRANSFORM = WEIGHTS.transforms()
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(EVAL_TRANSFORM.mean, EVAL_TRANSFORM.std),
])


def find_photo_folders(args):
    """Return the folders to read, each with one subfolder per category."""
    if args.photos_dir:
        return [args.photos_dir]
    sample = args.data_dir / "hymenoptera_data"
    if not sample.exists():
        download_and_extract_archive(SAMPLE_URL, args.data_dir)
    # The sample comes in two parts. They are joined here and split again below.
    return [sample / "train", sample / "val"]


def load_data(folders, batch_size, seed):
    """Split the photos: 60% for training, 15% for validation and 25% for the test."""
    def read(transform):
        parts = [datasets.ImageFolder(folder, transform) for folder in folders]
        if any(part.classes != parts[0].classes for part in parts):
            raise ValueError("All folders must have the same categories.")
        return ConcatDataset(parts), parts[0].classes

    # Same photos, read in two ways: with random changes for training, without for evaluation.
    augmented, classes = read(TRAIN_TRANSFORM)
    plain, _ = read(EVAL_TRANSFORM)

    order = torch.randperm(len(plain), generator=torch.Generator().manual_seed(seed)).tolist()
    n_train, n_val = int(0.60 * len(order)), int(0.15 * len(order))
    if min(n_train, n_val, len(order) - n_train - n_val) < 1:
        raise ValueError("Too few photos. Use at least 20, ideally 50 or more per category.")
    train_idx = order[:n_train]
    val_idx = order[n_train:n_train + n_val]
    test_idx = order[n_train + n_val:]
    print(f"Categories: {', '.join(classes)}")
    print(f"Photos: {len(train_idx)} training, {len(val_idx)} validation, {len(test_idx)} test")
    return (
        DataLoader(Subset(augmented, train_idx), batch_size=batch_size, shuffle=True),
        DataLoader(Subset(plain, val_idx), batch_size=batch_size),
        DataLoader(Subset(plain, test_idx), batch_size=batch_size),
        DataLoader(Subset(plain, train_idx), batch_size=batch_size),  # without random changes
        classes,
    )


def build_model(experiment, n_classes):
    model = resnet18(weights=None if experiment == "scratch" else WEIGHTS)
    if experiment == "features":
        # Freeze the pretrained layers: they will not be changed by the training.
        for parameter in model.parameters():
            parameter.requires_grad = False
    # Replace the last layer, which had 1000 outputs, one per ImageNet category.
    # A new layer is trainable by default, even when the others are frozen.
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def train_one_epoch(model, loader, optimizer, device, frozen):
    model.train()
    if frozen:
        # Batch normalization layers update their statistics in training mode even
        # when frozen, so only the new layer is put in that mode.
        model.eval()
        model.fc.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        loss = F.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """Return the average loss, the accuracy and the prediction for each photo."""
    model.eval()
    logits, labels = [], []
    for images, batch_labels in loader:
        logits.append(model(images.to(device)).cpu())
        labels.append(batch_labels)
    logits, labels = torch.cat(logits), torch.cat(labels)
    predictions = logits.argmax(dim=1)
    return F.cross_entropy(logits, labels).item(), (predictions == labels).float().mean().item(), predictions


def run_experiment(name, train_loader, val_loader, n_classes, args, device):
    torch.manual_seed(args.seed)
    model = build_model(name, n_classes).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    # Fine-tuning uses a smaller learning rate, to adjust the pretrained weights
    # without destroying what they already learned.
    lr = 1e-4 if name == "fine-tuning" else 1e-3
    optimizer = torch.optim.Adam(trainable, lr=lr)

    print(f"\n=== {name} ({sum(p.numel() for p in trainable):,} trainable weights) ===")
    best_loss, best_state = float("inf"), None
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, frozen=name == "features")
        val_loss, val_accuracy, _ = evaluate(model, val_loader, device)
        history.append({"experiment": name, "epoch": epoch, "train_loss": round(train_loss, 5),
                        "val_loss": round(val_loss, 5), "val_accuracy": round(val_accuracy, 5)})
        # Keep the weights from the best epoch, which is not always the last one.
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
        print(
            f"Epoch {epoch}/{args.epochs}  train loss {train_loss:.3f}  "
            f"val loss {val_loss:.3f}  val accuracy {val_accuracy:.1%}"
        )
    print(f"Training time: {time.perf_counter() - start:.0f}s")
    model.load_state_dict(best_state)
    return model, best_loss, history


def parse_args():
    parser = argparse.ArgumentParser(description="Transfer learning with a pretrained ResNet-18.")
    parser.add_argument("--photos-dir", type=Path, help="folder with one subfolder per category")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is available")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_DATA_DIR / "photo_classifier.pt",
                        help="where to save the best model")
    parser.add_argument("--output-dir", type=Path, help="where to save figures and numbers")
    args = parser.parse_args()
    if args.output_dir is None:
        # Results from your own photos stay outside the repository, like the photos.
        args.output_dir = args.model_path.parent / "photo_classifier" if args.photos_dir else OUTPUT_DIR
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")
    train_loader, val_loader, test_loader, plain_train_loader, classes = load_data(
        find_photo_folders(args), args.batch_size, args.seed)

    test_labels = torch.cat([labels for _, labels in test_loader])
    models, histories, summary = {}, {}, {}
    for name in args.experiments:
        model, val_loss, histories[name] = run_experiment(name, train_loader, val_loader, len(classes), args, device)
        test_loss, test_accuracy, predictions = evaluate(model, test_loader, device)
        train_loss, train_accuracy, _ = evaluate(model, plain_train_loader, device)
        models[name] = model
        summary[name] = {
            "trainable_weights": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "best_epoch": min(histories[name], key=lambda row: row["val_loss"])["epoch"],
            "val_loss": round(val_loss, 5),
            "train_accuracy": round(train_accuracy, 4),
            "test_loss": round(test_loss, 5),
            "test_accuracy": round(test_accuracy, 4),
            # Positions in the test set, to see if two models fail on the same photos.
            "wrong_test_photos": (predictions != test_labels).nonzero().flatten().tolist(),
        }

    print("\nExperiment    Train accuracy  Test accuracy  Test loss")
    for name, row in summary.items():
        print(f"{name:12s}  {row['train_accuracy']:14.1%}  {row['test_accuracy']:13.1%}  {row['test_loss']:9.3f}")

    # Choose by validation loss: choosing by the test result would make it too optimistic.
    best = min(summary, key=lambda name: summary[name]["val_loss"])
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"classes": classes, "weights": models[best].state_dict()}, args.model_path)
    print(f"\nBest model ({best}) saved in {args.model_path}")

    settings = {"epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed}
    loaders = {"training": plain_train_loader, "validation": val_loader, "test": test_loader}
    helpers.save_outputs(args.output_dir, settings, device, classes, loaders,
                         resnet18(weights=WEIGHTS), WEIGHTS.meta["categories"], models, histories, summary, best)


if __name__ == "__main__":
    main()
