"""Predict the drag and lift of a simplified car from its shape (AhmedML).

This script has what the exercise is about: the data, the standardization, the
baselines, the model, the training loop and the evaluation. It is the first
regression of the series: the network returns two quantities, not a class.

The supporting code (figures and files) is in helpers.py, and the formulas that
turn the coefficients into forces are in physics.py.

Data: AhmedML, by Ashton et al. (2024), licence CC BY-SA 4.0
https://caemldatasets.org/ahmedml/

Run: python train_ahmed.py
"""

import copy
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import helpers

# ---------------------------------------------------------------- Settings ---

SPLIT = "full"           # official split: "full", "medium", "scarce", "super_scarce", "high_drag"...
EPOCHS = 200             # passes over the training data
BATCH_SIZE = 32          # cars per weight update
LEARNING_RATE = 1e-2     # size of each update
WEIGHT_DECAY = 0.1       # pulls the weights towards zero, against overfitting
SEEDS = [0, 1, 2, 3, 4]  # one network is trained with each seed

DEVICE = "cpu"  # the network is so small that a GPU is not needed; "cuda" uses it

INPUT_DIR = Path(__file__).parent / "input"  # tables of the dataset; each run replaces them
MODEL_PATH = Path.home() / ".cache" / "ai_studies" / "ahmed_body.pt"  # outside the repository
OUTPUT_DIR = Path(__file__).parent / "output"

# A fixed version of the dataset, so that the results do not change if it does.
REVISION = "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15"
DATA_URL = f"https://huggingface.co/datasets/neashton/ahmedml/resolve/{REVISION}"
FILES = ["geo_parameters_all.csv", "force_mom_varref_all.csv", "splits/manifest.json"]

# Columns of the dataset: lengths in mm, angle in degrees. Two others are left
# out, because they follow from the length and the angle of the slant.
INPUTS = ["body-length", "body-height", "body-width", "front-arc-diameter",
          "slant-surface-length", "slant-angle-degrees"]
OUTPUTS = ["cd", "cl"]


# -------------------------------------------------------------------- Data ---

def download_tables():
    """Download the tables to the input folder, replacing the ones that are there.

    Without a connection, the copies in the folder are used.
    """
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = INPUT_DIR / Path(name).name
        try:
            # The old file is replaced only when the new one is complete.
            torch.hub.download_url_to_file(f"{DATA_URL}/{name}", str(path), progress=False)
        except OSError as error:
            if not path.exists():
                raise
            print(f"Could not download {path.name} ({error}). Using the copy in {INPUT_DIR}")


def read_table(name):
    """Read a CSV file as {run number: row}."""
    with open(INPUT_DIR / name, newline="", encoding="utf-8") as file:
        return {int(row["run"]): row for row in csv.DictReader(file, skipinitialspace=True)}


def load_data(split):
    """Download the tables and return {part: (shapes, coefficients)}.

    The simulations take 3 TB, but the shapes and the coefficients of all the
    cars are in two small tables.
    """
    download_tables()
    geometry = read_table("geo_parameters_all.csv")
    # "varref": the coefficients use the frontal area of each car, not the same
    # area for all. They describe the shape, and the size is left to physics.py.
    forces = read_table("force_mom_varref_all.csv")
    manifest = json.loads((INPUT_DIR / "manifest.json").read_text(encoding="utf-8"))

    parts = {}
    for part in ("train", "val", "test"):
        runs = [int(name.removeprefix("run_")) for name in manifest[f"{split}_{part}"]]
        # Run 500 is in the splits, but its shape is not in the table.
        runs = [run for run in runs if run in geometry and run in forces]
        parts[part] = (
            torch.tensor([[float(geometry[run][name]) for name in INPUTS] for run in runs]),
            torch.tensor([[float(forces[run][name]) for name in OUTPUTS] for run in runs]),
        )
    return parts


# --------------------------------------------------------------- Baselines ---

def linear_terms(z):
    return torch.cat([torch.ones(len(z), 1), z], dim=1)


def quadratic_terms(z):
    """The linear terms, plus all the squares and products of two inputs."""
    i, j = torch.triu_indices(z.shape[1], z.shape[1])
    return torch.cat([linear_terms(z), z[:, i] * z[:, j]], dim=1)


def baseline_predictions(train_x, train_y, x):
    """What can be done without a network. If it is not better than this, it is not needed."""
    mean, std = train_x.mean(dim=0), train_x.std(dim=0)
    train_z, z = (train_x - mean) / std, (x - mean) / std
    predictions = {"mean": train_y.mean(dim=0).expand(len(x), -1)}
    for name, terms in (("linear", linear_terms), ("quadratic", quadratic_terms)):
        # Least squares gives the best coefficients directly, with no training loop.
        coefficients = torch.linalg.lstsq(terms(train_z), train_y).solution
        predictions[name] = terms(z) @ coefficients
    return predictions


# ------------------------------------------------------------------- Model ---

class AhmedNet(nn.Module):
    """A fully connected network: 6 dimensions -> 64 hidden units -> 64 hidden units -> Cd and Cl.

    It receives millimeters and degrees, and returns coefficients. Inside, all
    the quantities are standardized: mean 0 and standard deviation 1.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(INPUTS), 64),
            nn.SiLU(),  # similar to ReLU but smooth, as the coefficients should be
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, len(OUTPUTS)),  # no activation: the outputs can have any value
        )
        # Buffers are saved with the weights, but the optimizer does not change them.
        for name, size in (("x_mean", len(INPUTS)), ("x_std", len(INPUTS)),
                           ("y_mean", len(OUTPUTS)), ("y_std", len(OUTPUTS))):
            self.register_buffer(name, torch.ones(size))

    def set_scales(self, x, y):
        """Use only training cars here: the others must not influence the model in any way."""
        self.x_mean, self.x_std = x.mean(dim=0), x.std(dim=0)
        self.y_mean, self.y_std = y.mean(dim=0), y.std(dim=0)

    def forward(self, x):
        return self.y_mean + self.y_std * self.layers((x - self.x_mean) / self.x_std)


# ---------------------------------------------------------------- Training ---

def loss_fn(model, predictions, targets):
    """Mean squared error, in standard deviations.

    Cl varies five times more than Cd. Without the division, the network would
    care almost only about Cl.
    """
    return ((predictions - targets) / model.y_std).pow(2).mean()


def train_model(seed, train, validation):
    """Train one network and return it as it was in its best epoch, with its history."""
    torch.manual_seed(seed)
    (x, y), (val_x, val_y) = train, validation
    model = AhmedNet()
    model.set_scales(x, y)
    model.to(DEVICE)
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    history = []
    best_loss, best_state = float("inf"), None
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for shapes, targets in loader:
            shapes, targets = shapes.to(DEVICE), targets.to(DEVICE)
            # The same four steps as in exercise 01.
            loss = loss_fn(model, model(shapes), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(shapes)

        with torch.no_grad():
            val_loss = loss_fn(model, model(val_x.to(DEVICE)), val_y.to(DEVICE)).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
        history.append({"seed": seed, "epoch": epoch, "train_loss": total_loss / len(x), "val_loss": val_loss})

    model.load_state_dict(best_state)
    return model, history


# -------------------------------------------------------------- Evaluation ---

@torch.no_grad()
def predict(models, x):
    """Predictions of every network: [network, car, coefficient]."""
    return torch.stack([model(x.to(DEVICE)).cpu() for model in models])


def scores(predictions, targets):
    """Errors of Cd and Cl. R2 is 1 for a perfect model, and 0 for one that always gives the mean."""
    errors = predictions - targets
    r2 = 1 - errors.pow(2).sum(dim=0) / (targets - targets.mean(dim=0)).pow(2).sum(dim=0)
    return {"mae": errors.abs().mean(dim=0).tolist(), "rmse": errors.pow(2).mean(dim=0).sqrt().tolist(),
            "r2": r2.tolist()}


# --------------------------------------------------------------------- Run ---

def main():
    print(f"Device: {DEVICE}")
    data = load_data(SPLIT)
    print("Cars: " + ", ".join(f"{len(x)} {part}" for part, (x, _) in data.items()))
    print(f"Parameters: {helpers.count_parameters(AhmedNet()):,}")

    models, histories = [], []
    start = time.perf_counter()
    for seed in SEEDS:
        model, history = train_model(seed, data["train"], data["val"])
        best = min(history, key=lambda row: row["val_loss"])
        print(f"Seed {seed}  best epoch {best['epoch']:3d}  train loss {best['train_loss']:.4f}  "
              f"val loss {best['val_loss']:.4f}")
        models.append(model)
        histories.append(history)
    seconds = time.perf_counter() - start
    print(f"Training time: {seconds:.0f}s")

    # The test cars are used only here, after all the choices were made.
    test_x, test_y = data["test"]
    predictions = predict(models, test_x)
    results = {name: scores(values, test_y)
               for name, values in baseline_predictions(*data["train"], test_x).items()}
    for seed, values in zip(SEEDS, predictions):
        results[f"network, seed {seed}"] = scores(values, test_y)
    # Each network makes different mistakes, and part of them cancel out in the average.
    results["average of the networks"] = scores(predictions.mean(dim=0), test_y)
    for name, row in results.items():
        print(f"{name:24s}" + "".join(f"  {output}: MAE {row['mae'][i]:.4f}  R2 {row['r2'][i]:6.3f}"
                                      for i, output in enumerate(OUTPUTS)))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_x = data["train"][0]
    torch.save({"inputs": INPUTS, "weights": [model.state_dict() for model in models],
                "lowest": train_x.min(dim=0).values, "highest": train_x.max(dim=0).values}, MODEL_PATH)

    settings = {"split": SPLIT, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY, "seeds": SEEDS, "dataset_revision": REVISION}
    helpers.save_outputs(OUTPUT_DIR, settings, DEVICE, models[0], data, histories, results, predictions,
                         lambda x: predict(models, x), seconds)


if __name__ == "__main__":
    main()
