"""Classify new photos with the model saved by train_transfer.py.

Run:  python predict.py photo1.jpg photo2.jpg
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

DEFAULT_MODEL_PATH = Path.home() / ".cache" / "ai_studies" / "photo_classifier.pt"


def load_model(path):
    # weights_only=True refuses files that try to run code when they are loaded.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    return model, checkpoint["classes"]


def main():
    parser = argparse.ArgumentParser(description="Classify photos with the saved model.")
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if not args.model_path.exists():
        parser.error(f"{args.model_path} not found. Run train_transfer.py first.")

    model, classes = load_model(args.model_path)
    prepare = ResNet18_Weights.DEFAULT.transforms()
    for path in args.photos:
        image = prepare(Image.open(path).convert("RGB"))
        with torch.no_grad():
            # The network expects a batch, so add a dimension: [3, 224, 224] -> [1, 3, 224, 224].
            probabilities = model(image.unsqueeze(0)).softmax(dim=1)[0]
        best = probabilities.argmax().item()
        print(f"{path.name}: {classes[best]} ({probabilities[best].item():.1%})")


if __name__ == "__main__":
    main()
