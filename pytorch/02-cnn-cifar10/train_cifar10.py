"""Compare a fully connected network with convolutional networks on CIFAR-10.

This script has what the exercise is about: the data and its augmentation, the
two models, the training loop and the evaluation. It trains three networks, one
after the other:

  mlp              fully connected network, the baseline
  cnn              small convolutional network
  cnn-regularized  the same CNN, with data augmentation and dropout

The supporting code (figures and files) is in helpers.py.

Run: python train_cifar10.py
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

import helpers

# ---------------------------------------------------------------- Settings ---

EXPERIMENTS = ["mlp", "cnn", "cnn-regularized"]  # remove names to run only some

EPOCHS = 15            # passes over the training data
BATCH_SIZE = 128       # images per weight update
LEARNING_RATE = 0.001  # size of the first updates; it decreases during the training
DROPOUT = 0.3          # fraction of the features ignored, in cnn-regularized
SEED = 0               # makes runs comparable

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # "cpu" ignores the GPU

DATA_DIR = Path.home() / ".cache" / "ai_studies"  # outside the repository
OUTPUT_DIR = Path(__file__).parent / "output"


# -------------------------------------------------------------------- Data ---

def load_data():
    """Download CIFAR-10 if needed and return (images, labels) for training, validation and test, and the class names.

    The dataset is small enough to keep whole in GPU memory. This avoids preparing
    the images one by one on the CPU, as the MNIST exercise does.
    """
    full_train = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    test = datasets.CIFAR10(DATA_DIR, train=False, download=True)

    def to_tensors(dataset):
        # [N, height, width, color] -> [N, color, height, width], as PyTorch expects.
        images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).to(DEVICE)
        return images, torch.tensor(dataset.targets, device=DEVICE)

    # The split between training and validation is the same for every SEED.
    images, labels = to_tensors(full_train)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(0)).to(DEVICE)
    train, validation = order[:45_000], order[45_000:]

    return (
        (images[train], labels[train]),
        (images[validation], labels[validation]),
        to_tensors(test),
        full_train.classes,
    )


def normalize(images):
    """Convert 0..255 integers to numbers centered on zero, which are easier to train on."""
    return images.float() / 127.5 - 1.0


def augment(images):
    """Randomly flip and shift each image, so the network almost never sees the same one twice."""
    n, _, height, width = images.shape

    # Horizontal flip, for about half of the images.
    flip = torch.rand(n, device=DEVICE) < 0.5
    images = torch.where(flip[:, None, None, None], images.flip(3), images)

    # Shift by up to 4 pixels: add a border, then cut a 32x32 window at a random position.
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
    rows = torch.randint(0, 9, (n, 1), device=DEVICE) + torch.arange(height, device=DEVICE)
    cols = torch.randint(0, 9, (n, 1), device=DEVICE) + torch.arange(width, device=DEVICE)
    which = torch.arange(n, device=DEVICE)[:, None, None]
    shifted = padded[which, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    # permute only changes how the memory is read. Without contiguous(), which reorders
    # it, the convolutions took about 5 times longer on a GTX 1660 Ti.
    return shifted.contiguous()


# ------------------------------------------------------------------ Models ---

class MLP(nn.Module):
    """A fully connected network: 3072 values -> 512 hidden units -> 256 hidden units -> 10 scores.

    Every value is an independent input, with no notion of position.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),  # [batch, 3, 32, 32] -> [batch, 3072]
            nn.Linear(3 * 32 * 32, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),  # one score (logit) per class
        )

    def forward(self, images):
        return self.layers(images)


def conv_block(channels_in, channels_out):
    """Two convolutions, then a pooling layer that halves the height and the width."""
    return nn.Sequential(
        # A 3x3 filter slides over the image, so the same weights are reused everywhere.
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),  # keeps the values in a stable range
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    """Three convolutional blocks: 32x32 -> 16x16 -> 8x8 -> 4x4, with more filters at each step."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(),  # [batch, 128, 4, 4] -> [batch, 2048]
            nn.Dropout(dropout),  # randomly ignores some features during training
            nn.Linear(128 * 4 * 4, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


# ---------------------------------------------------------------- Training ---

def train_one_epoch(model, data, optimizer, use_augmentation):
    """Go through the training data once and return the average loss."""
    model.train()  # turns dropout on
    images, labels = data
    total_loss = 0.0

    for batch in torch.randperm(len(images), device=DEVICE).split(BATCH_SIZE):
        inputs = augment(images[batch]) if use_augmentation else images[batch]

        # The same four steps as in the MNIST exercise.
        logits = model(normalize(inputs))
        loss = F.cross_entropy(logits, labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.detach() * len(batch)

    return (total_loss / len(images)).item()


def train_model(name, train, validation):
    """Create and train the network of one experiment. Return it with the numbers of each epoch."""
    torch.manual_seed(SEED)
    regularized = name == "cnn-regularized"
    model = MLP() if name == "mlp" else CNN(dropout=DROPOUT if regularized else 0.0)
    model = model.to(DEVICE)
    print(f"\n{name}: {helpers.count_parameters(model):,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Lower the learning rate gradually: large steps first, fine adjustments at the end.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train, optimizer, use_augmentation=regularized)
        val_loss, val_accuracy, _ = evaluate(model, validation)
        scheduler.step()
        seconds = time.perf_counter() - start

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_accuracy": val_accuracy, "seconds": seconds})
        print(f"Epoch {epoch:2d}/{EPOCHS}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
              f"val accuracy {val_accuracy:.2%}  ({seconds:.1f}s)")

    return model, history


# -------------------------------------------------------------- Evaluation ---

@torch.no_grad()  # no gradients needed here, which saves time and memory
def evaluate(model, data):
    """Return the average loss, the accuracy and the scores, without changing the model."""
    model.eval()  # turns dropout off
    images, labels = data
    logits = torch.cat([model(normalize(batch)) for batch in images.split(1000)])
    # The predicted class is the one with the highest score.
    correct = (logits.argmax(dim=1) == labels).sum().item()
    return F.cross_entropy(logits, labels).item(), correct / len(labels), logits.cpu()


# --------------------------------------------------------------------- Run ---

def main():
    print(f"Device: {DEVICE}")
    train, validation, test, classes = load_data()

    runs = {}
    for name in EXPERIMENTS:
        model, history = train_model(name, train, validation)
        test_loss, test_accuracy, logits = evaluate(model, test)
        # Measured again after the training, on the original images and without
        # dropout, so that it can be compared with the test accuracy.
        train_loss, train_accuracy, _ = evaluate(model, train)
        print(f"Test accuracy: {test_accuracy:.2%}   Test loss: {test_loss:.4f}   "
              f"Training accuracy: {train_accuracy:.2%}")

        runs[name] = {"parameters": helpers.count_parameters(model), "history": history, "logits": logits,
                      "train_loss": train_loss, "train_accuracy": train_accuracy,
                      "test_loss": test_loss, "test_accuracy": test_accuracy}

    # Different versions of the same images, to show what the augmentation does.
    originals = train[0][:3]
    augmented = torch.stack([originals] + [augment(originals) for _ in range(7)], dim=1)

    settings = {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE, "dropout": DROPOUT, "seed": SEED}
    helpers.save_outputs(OUTPUT_DIR, settings, DEVICE, runs, test, classes, augmented)


if __name__ == "__main__":
    main()
