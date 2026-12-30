"""Train a small neural network to recognize handwritten digits (MNIST).

This script has what the exercise is about: the data split, the model, the
training loop and the evaluation. The loop is written by hand on purpose, to
show what libraries such as PyTorch Lightning automate.

The supporting code (figures and files) is in helpers.py.

Run: python train_mnist.py
"""

import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import helpers

# ---------------------------------------------------------------- Settings ---

EPOCHS = 5           # passes over the training data
BATCH_SIZE = 64      # images per weight update
LEARNING_RATE = 0.1  # size of each update
SEED = 0             # makes runs comparable

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # "cpu" ignores the GPU

DATA_DIR = Path.home() / ".cache" / "ai_studies"  # outside the repository
OUTPUT_DIR = Path(__file__).parent / "output"


# -------------------------------------------------------------------- Data ---

def load_data():
    """Download MNIST if needed and return the train, validation and test loaders."""
    # ToTensor converts each image to a tensor with values between 0 and 1.
    to_tensor = transforms.ToTensor()
    full_train = datasets.MNIST(
        DATA_DIR, train=True, download=True, transform=to_tensor)
    test = datasets.MNIST(DATA_DIR, train=False,
                          download=True, transform=to_tensor)

    # Validation images are held out from training to follow progress. The test
    # images are used only once, at the end, for an unbiased final result.
    train, validation = random_split(full_train, [55_000, 5_000])

    return (
        DataLoader(train, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(validation, batch_size=1000),
        DataLoader(test, batch_size=1000),
    )


# ------------------------------------------------------------------- Model ---

class DigitClassifier(nn.Module):
    """A fully connected network: 784 pixels -> 128 hidden units -> 128 hidden units -> 10 scores."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),  # [batch, 1, 28, 28] -> [batch, 784]
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 128),   # second hidden layer
            nn.ReLU(),  # without a non-linearity, the layers would act as one
            nn.Linear(128, 10),  # one score (logit) per digit, 0 to 9
        )

    def forward(self, images):
        return self.layers(images)


# ---------------------------------------------------------------- Training ---

def train_one_epoch(model, loader, loss_fn, optimizer):
    """Go through the training data once and return the average loss."""
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # 1. Forward pass: compute the predictions.
        logits = model(images)

        # 2. Loss: a single number that measures how wrong they are.
        loss = loss_fn(logits, labels)

        # 3. Backward pass: compute the gradient of the loss for each weight.
        #    Gradients accumulate by default, so clear the previous ones first.
        optimizer.zero_grad()
        loss.backward()

        # 4. Update: move each weight a little in the direction that lowers the loss.
        optimizer.step()

        total_loss += loss.item() * len(images)

    return total_loss / len(loader.dataset)


# -------------------------------------------------------------- Evaluation ---

@torch.no_grad()  # no gradients needed here, which saves time and memory
def evaluate(model, loader, loss_fn):
    """Return the average loss, the accuracy and the scores, without changing the model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    all_logits = []

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item() * len(images)
        # The predicted digit is the one with the highest score.
        correct += (logits.argmax(dim=1) == labels).sum().item()
        all_logits.append(logits.cpu())

    return total_loss / len(loader.dataset), correct / len(loader.dataset), torch.cat(all_logits)


# --------------------------------------------------------------------- Run ---

def main():
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")

    train_loader, validation_loader, test_loader = load_data()
    model = DigitClassifier().to(DEVICE)
    print(f"Parameters: {helpers.count_parameters(model):,}")

    # CrossEntropyLoss expects raw scores: it applies softmax internally.
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)

    history = []
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_accuracy, _ = evaluate(model, validation_loader, loss_fn)
        seconds = time.perf_counter() - start

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_accuracy": val_accuracy, "seconds": seconds})
        print(f"Epoch {epoch}/{EPOCHS}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
              f"val accuracy {val_accuracy:.2%}  ({seconds:.1f}s)")

    test_loss, test_accuracy, logits = evaluate(model, test_loader, loss_fn)
    print(f"Test accuracy: {test_accuracy:.2%}   Test loss: {test_loss:.4f}")

    settings = {"epochs": EPOCHS, "batch_size": BATCH_SIZE,
                "lr": LEARNING_RATE, "seed": SEED}
    helpers.save_outputs(OUTPUT_DIR, settings, DEVICE, model, history,
                         test_loader.dataset, logits, test_loss, test_accuracy)


if __name__ == "__main__":
    main()
