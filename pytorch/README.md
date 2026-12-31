# PyTorch studies

Exercises in order, each one adding a new idea to the previous ones.

| Exercise | Main ideas | Status |
| --- | --- | --- |
| [00. Tensors](00-tensors/) | Tensors, shapes, broadcasting, GPU, autograd, a first fit | Done |
| [01. MNIST](01-mnist/) | Training loop, loss, gradients, optimizer | Done |
| [02. CNN on CIFAR-10](02-cnn-cifar10/) | Convolutions, data augmentation, dropout | Done |
| [03. PINN for the heat equation](03-pinn-heat-equation/) | Physics in the loss function, higher-order derivatives | Done |
| [04. Transfer learning](04-transfer-learning/) | Pretrained models, saving and loading | Done |
| [05. Mini-GPT](05-mini-gpt/) | Attention, transformers, text generation | Done |
| [06. Drag of a simplified car](06-ahmed-body/) | Regression, standardization, baselines, averaging networks | Done |

Exercises 01 to 06 also have a report, with more results and the theory behind them: [MNIST](01-mnist/report/report.pdf), [CNN](02-cnn-cifar10/report/report.pdf), [PINN](03-pinn-heat-equation/report/report.pdf), [transfer learning](04-transfer-learning/report/report.pdf), [mini-GPT](05-mini-gpt/report/report.pdf) and [drag of a car](06-ahmed-body/report/report.pdf).

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from the repository root, in PowerShell:

```powershell
uv venv .venv --python 3.12 --seed
uv pip install --python .venv\Scripts\python.exe -r pytorch\requirements.txt --torch-backend=auto
```

`--torch-backend=auto` picks the PyTorch build that matches the computer: a CUDA build if there is a supported NVIDIA GPU, or the CPU build otherwise. The CUDA build takes more than 3 GB of disk space.
