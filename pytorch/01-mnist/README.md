# 01. MNIST: training a first neural network

[`train_mnist.py`](train_mnist.py) trains a small network to recognize handwritten digits from the MNIST dataset. The training loop is written by hand, to show what happens at each step before moving on to libraries that hide it.

| File | Content |
| --- | --- |
| [`train_mnist.py`](train_mnist.py) | What this exercise studies: data split, model, training loop and evaluation |
| [`helpers.py`](helpers.py) | Supporting code: figures and files |
| [`output/`](output/) | Figures and numbers from the last run |
| [`report/`](report/) | Report in LaTeX, with the problem, the theory, the results and examples of predictions: [PDF](report/report.pdf) |

## Run

Set up the environment first, as described in [Setup](../README.md#setup). Then, from the repository root:

```powershell
.venv\Scripts\python.exe pytorch\01-mnist\train_mnist.py
```

The first run downloads the dataset to `.cache\ai_studies` in the user folder, outside the repository.

The settings are constants at the top of `train_mnist.py`: `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `SEED`, `DEVICE`, `DATA_DIR` and `OUTPUT_DIR`. Set `DEVICE = "cpu"` to ignore the GPU.

Each run replaces the files in `output/`. To keep them, change `OUTPUT_DIR` first. The [report](report/report.pdf) discusses the results, with the theory.

To build the report again, with a LaTeX distribution such as [MiKTeX](https://miktex.org/), run this twice in the `report` folder (the second time resolves the references):

```powershell
pdflatex -aux-directory=build report.tex
```

`-aux-directory` exists only in MiKTeX. With TeX Live, leave it out. The look of the report comes from `academic-reports.sty`, in the same folder.

## How it works

The data is split into three parts, each with its own purpose:

| Part | Images | Used for |
| --- | --- | --- |
| Training | 55,000 | Adjusting the weights |
| Validation | 5,000 | Following progress after each epoch |
| Test | 10,000 | Measuring the final result, only once |

The network has two hidden layers with 128 units each, and 118,282 parameters (weights and biases). For each batch of 64 images, the loop repeats four steps:

| Step | Code | What happens |
| --- | --- | --- |
| 1. Forward pass | `logits = model(images)` | The network produces one score per digit. |
| 2. Loss | `loss = loss_fn(logits, labels)` | One number measures how wrong the scores are. |
| 3. Backward pass | `loss.backward()` | Autograd computes the gradient: how the loss changes with each weight. |
| 4. Update | `optimizer.step()` | Each weight moves a little in the direction that lowers the loss. |

`optimizer.zero_grad()` runs before step 3, because PyTorch adds new gradients to the old ones by default.

One pass over all the training images is an **epoch**. The **learning rate** sets the size of each update.

## Results

With 5 epochs, batch size 64, learning rate 0.1 and seed 0, on a GTX 1660 Ti Max-Q:

| Epoch | Training loss | Validation loss | Validation accuracy |
| --- | --- | --- | --- |
| 1 | 0.5159 | 0.2468 | 92.88% |
| 2 | 0.2027 | 0.1871 | 93.80% |
| 3 | 0.1376 | 0.1464 | 95.52% |
| 4 | 0.1061 | 0.1183 | 96.34% |
| 5 | 0.0847 | 0.0982 | 97.10% |

**Test accuracy: 97.09%.** The best digit is 0 (98.6%) and the worst is 5 (94.4%).

![Losses and validation accuracy after each epoch](output/training.png)

The first six test images are easy. In the six with the lowest confidence, the probability is divided among several digits (the black bar is the correct one):

![Predictions for easy and difficult images](output/predictions.png)

- **The second hidden layer brings no clear gain.** With seeds 0, 1 and 2, the accuracy is 97.09%, 95.63% and 96.92%. With a single hidden layer it was 96.48%, 96.43% and 96.56%. One seed is not enough to compare two networks.
- **The model was still improving.** Both losses were falling at epoch 5, so more epochs would probably help.
- **The GPU made no real difference.** Running at the same time, both took 10 to 13 seconds per epoch. The network is so small that most of the time probably goes into loading the images, which happens on the CPU either way.
- **Results vary slightly between devices.** The CPU run reached 97.13%, because rounding differs between the two.

## Experiments to try

Change the settings at the top of `train_mnist.py`, and predict the result before running each one:

1. **Learning rate:** `LEARNING_RATE = 0.01`, then `1.0`. What happens when the updates are too small or too large?
2. **More epochs:** `EPOCHS = 20`. Does the validation loss keep falling, or does it start to rise while the training loss still falls? The second case is **overfitting**.
3. **Batch size:** `BATCH_SIZE = 512`. The epochs should be faster, but there are fewer weight updates. What happens to the accuracy?
4. **No activation:** remove both `nn.ReLU()` from the model. How much accuracy is lost when the network can only learn linear relations?
5. **Another optimizer:** replace `torch.optim.SGD` with `torch.optim.Adam` and use `LEARNING_RATE = 0.001`.

## References

- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch official examples](https://github.com/pytorch/examples)
