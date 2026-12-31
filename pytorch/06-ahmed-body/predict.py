"""Predict the drag and lift of a new shape with the networks saved by train_ahmed.py.

Without options, it uses the original Ahmed body, with a slant of 25 degrees.

Run:  python predict.py --slant-angle 35 --speed 30
"""

import argparse
from pathlib import Path

import torch

import physics
from train_ahmed import INPUTS, MODEL_PATH, AhmedNet


def load_models(path):
    # weights_only=True refuses files that try to run code when they are loaded.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["inputs"] != INPUTS:
        raise SystemExit(f"{path} was trained with other inputs. Run train_ahmed.py again.")
    models = []
    for weights in checkpoint["weights"]:
        model = AhmedNet()
        model.load_state_dict(weights)
        models.append(model.eval())
    return models, checkpoint["lowest"], checkpoint["highest"]


def main():
    parser = argparse.ArgumentParser(description="Predict the drag and lift of an Ahmed body.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--length", type=float, default=1044, help="body length, in mm")
    parser.add_argument("--height", type=float, default=288, help="body height, in mm")
    parser.add_argument("--width", type=float, default=389, help="body width, in mm")
    parser.add_argument("--front-radius", type=float, default=100, help="radius of the front edges, in mm")
    parser.add_argument("--slant-length", type=float, default=222, help="length of the slanted surface, in mm")
    parser.add_argument("--slant-angle", type=float, default=25, help="angle of the slanted surface, in degrees")
    parser.add_argument("--speed", type=float, default=physics.SPEED, help="speed in air, in m/s")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH, help="networks to use")
    args = parser.parse_args()
    if not args.model_path.exists():
        parser.error(f"{args.model_path} not found. Run train_ahmed.py first.")

    models, lowest, highest = load_models(args.model_path)
    # The same order as INPUTS. The dataset has the diameter of the front edges, not the radius.
    shape = torch.tensor([[args.length, args.height, args.width, 2 * args.front_radius,
                           args.slant_length, args.slant_angle]])
    for name, value, low, high in zip(INPUTS, shape[0].tolist(), lowest.tolist(), highest.tolist()):
        if not low <= value <= high:
            print(f"Warning: {name} = {value:g} is outside the training range ({low:.0f} to {high:.0f}). "
                  "Do not trust this result.")

    with torch.no_grad():
        cd, cl = torch.stack([model(shape)[0] for model in models]).unbind(dim=1)

    area = physics.frontal_area(args.height, args.width)
    drag = physics.force(cd, area, args.speed)
    rows = [("Cd", cd, "", 3), ("Cl", cl, "", 3), ("Drag area", cd * area, "m2", 4), ("Drag force", drag, "N", 1),
            ("Lift force", physics.force(cl, area, args.speed), "N", 1),
            ("Drag power", physics.drag_power(drag, args.speed), "W", 0)]
    print(f"Average of {len(models)} networks, and the range of their answers:")
    for name, values, unit, digits in rows:
        print(f"  {name:11s}{values.mean():9.{digits}f} {unit:3s}"
              f"({values.min():.{digits}f} to {values.max():.{digits}f})")
    print(f"Frontal area {area:.4f} m2, speed {args.speed:g} m/s, "
          f"Reynolds number {physics.reynolds_number(args.length, args.speed):.2e} (simulations: 2.78e+06)")


if __name__ == "__main__":
    main()
