"""Write text with the model saved by train_gpt.py.

Run:  python generate.py --prompt "Capitú " --temperature 0.8
"""

import argparse
import sys
from pathlib import Path

import torch

from train_gpt import DEFAULT_DATA_DIR, GPT, Config, generate


def main():
    parser = argparse.ArgumentParser(description="Generate text with the trained mini-GPT.")
    parser.add_argument("--prompt", default="Capitú ", help="how the text begins")
    parser.add_argument("--length", type=int, default=500, help="characters to write")
    parser.add_argument("--temperature", type=float, default=0.8, help="higher values take more risks")
    parser.add_argument("--seed", type=int, help="repeat the same text")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_DATA_DIR / "mini_gpt.pt")
    args = parser.parse_args()
    if not args.model_path.exists():
        parser.error(f"{args.model_path} not found. Run train_gpt.py first.")
    if not args.prompt or args.temperature <= 0:
        parser.error("The prompt cannot be empty and the temperature must be above zero.")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
    model = GPT(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["weights"])

    sys.stdout.reconfigure(encoding="utf-8")  # accents, also when the output goes to a file
    print(generate(model, checkpoint["vocabulary"], args.prompt, args.length, args.temperature, "cpu"))


if __name__ == "__main__":
    main()
