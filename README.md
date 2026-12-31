# AI studies

Learn PyTorch step by step, with seven exercises that go from the first tensor to a small GPT and a model that predicts the drag of a car. Each one has commented code, the results of a real run and experiments to try.

They are for people who know Python and want to understand what happens inside a neural network. Exercises 01 to 06 also have a report in PDF, with the theory and a longer discussion of the results.

## Exercises

Each exercise uses ideas from the previous ones, so it is best to follow the order.

| Exercise | What it does | Result | Report |
| --- | --- | --- | --- |
| [00. Tensors](pytorch/00-tensors/) | Covers the basics in a notebook, and fits a line to data | The gradient from PyTorch matches the one computed by hand | |
| [01. MNIST](pytorch/01-mnist/) | Recognizes handwritten digits | 97.1% test accuracy | [PDF](pytorch/01-mnist/report/report.pdf) |
| [02. CNN on CIFAR-10](pytorch/02-cnn-cifar10/) | Classifies small color photos | 86.9% test accuracy, against 55.2% without convolutions | [PDF](pytorch/02-cnn-cifar10/report/report.pdf) |
| [03. PINN for the heat equation](pytorch/03-pinn-heat-equation/) | Solves a differential equation, with no dataset | 0.15% relative error | [PDF](pytorch/03-pinn-heat-equation/report/report.pdf) |
| [04. Transfer learning](pytorch/04-transfer-learning/) | Tells ants from bees with 238 training photos | 95% test accuracy, against 64% from random weights | [PDF](pytorch/04-transfer-learning/report/report.pdf) |
| [05. Mini-GPT](pytorch/05-mini-gpt/) | Writes text in the style of Machado de Assis | Real words and short expressions, but no meaning yet | [PDF](pytorch/05-mini-gpt/report/report.pdf) |
| [06. Drag of a simplified car](pytorch/06-ahmed-body/) | Predicts drag and lift from the shape, after learning from 399 simulations | Average error of 4% for the drag coefficient | [PDF](pytorch/06-ahmed-body/report/report.pdf) |

![Heat equation exercise: exact solution, neural network and the difference between them](pytorch/03-pinn-heat-equation/output/solution.png)

## Start

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 if it is missing. An NVIDIA GPU makes exercises 02, 04 and 05 faster, but is not required.

In PowerShell, on Windows:

```powershell
git clone https://github.com/rodrigoperaltamm/ai-studies
cd ai-studies

# Create the environment, shared by all the exercises
uv venv .venv --python 3.12 --seed
uv pip install --python .venv\Scripts\python.exe -r pytorch\requirements.txt --torch-backend=auto

# Run the first training
.venv\Scripts\python.exe pytorch\01-mnist\train_mnist.py
```

On Linux and macOS, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`, and `/` in the other paths. The exercises were only tested on Windows.

To study exercise 00, open its [notebook](pytorch/00-tensors/tensors.ipynb). It can be read on GitHub, without installing anything.

## How to study an exercise

1. Read its README, which explains the idea and shows the results.
2. Read the main script, such as `train_mnist.py`. The code that only draws figures and saves files is apart, in `helpers.py`.
3. Run it, and compare your numbers with the ones in the README. Small differences are normal.
4. Try the experiments at the end of the README.
5. Read the report, for the theory.
