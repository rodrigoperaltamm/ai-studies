# 02. Convolutional network on CIFAR-10

[`train_cifar10.py`](train_cifar10.py) classifies small color photos into 10 categories, and compares a fully connected network with convolutional neural networks (CNNs).

| File | Content |
| --- | --- |
| [`train_cifar10.py`](train_cifar10.py) | What this exercise studies: data augmentation, models, training loop and evaluation |
| [`helpers.py`](helpers.py) | Supporting code: figures and files |
| [`output/`](output/) | Figures and numbers from the last run |
| [`report/`](report/) | Report in LaTeX, with the problem, the theory, the results and examples of predictions: [PDF](report/report.pdf) |

## Run

Set up the environment first, as described in [Setup](../README.md#setup). Then, from the repository root:

```powershell
.venv\Scripts\python.exe pytorch\02-cnn-cifar10\train_cifar10.py
```

The first run downloads the dataset (170 MB) to `.cache\ai_studies` in the user folder, outside the repository. On a GTX 1660 Ti Max-Q, the three trainings take about 3 minutes.

The settings are constants at the top of `train_cifar10.py`: `EXPERIMENTS`, `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `DROPOUT`, `SEED`, `DEVICE`, `DATA_DIR` and `OUTPUT_DIR`. To run a single experiment, use for example `EXPERIMENTS = ["cnn"]`.

Each run replaces the files in `output/`. To keep them, change `OUTPUT_DIR` first. The [report](report/report.pdf) discusses the results, with the theory.

To build the report again, with a LaTeX distribution such as [MiKTeX](https://miktex.org/), run this twice in the `report` folder (the second time resolves the references):

```powershell
pdflatex -aux-directory=build report.tex
```

`-aux-directory` exists only in MiKTeX. With TeX Live, leave it out. If MiKTeX stops without finishing, although all the packages are installed, add `--disable-installer`. The look of the report comes from `academic-reports.sty`, in the same folder.

## How it works

Three experiments run one after the other, and each one builds on the previous one:

| Name | Network | Purpose |
| --- | --- | --- |
| `mlp` | Fully connected, as in the MNIST exercise | Baseline |
| `cnn` | Three convolutional blocks | Shows what convolutions add |
| `cnn-regularized` | The same CNN, with data augmentation and dropout | Shows how to reduce overfitting |

The images are divided into 45,000 for training, 5,000 for validation and 10,000 for the test. The training loop has the same four steps as in the [MNIST exercise](../01-mnist/README.md#how-it-works). The new ideas are:

- **Convolution:** a small 3x3 filter slides over the whole image. The same weights are reused at every position, so a pattern learned in one corner is recognized anywhere. A fully connected network has to learn it again for each position.
- **Pooling:** halves the height and the width, so the next layers see a larger part of the image.
- **Batch normalization:** keeps the values inside the network in a stable range, which makes training faster and more reliable.
- **Overfitting:** the network memorizes the training images instead of learning what is general. The sign is a training loss that keeps falling while the validation loss stops falling, or rises.
- **Data augmentation:** flips and shifts each training image at random, so the network almost never sees exactly the same image twice.
- **Dropout:** ignores some features at random during training, so the network cannot depend on only a few of them.

This is what the augmentation does to three training images:

![Three training images and random versions of each](output/augmentation.png)

## Results

With 15 epochs, batch size 128, learning rate 0.001 and seed 0, on a GTX 1660 Ti Max-Q:

| Experiment | Parameters | Training accuracy | Test accuracy |
| --- | --- | --- | --- |
| `mlp` | 1,707,274 | 92.82% | 55.19% |
| `cnn` | 307,946 | 100.00% | 84.56% |
| `cnn-regularized` | 307,946 | 91.17% | **86.89%** |

![Training and validation losses of the three experiments](output/losses.png)

- **The CNN is much better with 5.5 times fewer parameters.** What matters is that its structure suits images, not its size.
- **The `mlp` overfits.** Its validation loss is lowest at epoch 6 and rises afterwards, while the training loss keeps falling.
- **The `cnn` memorizes the training images.** Its training loss gets close to zero (0.007), but the validation loss stays near 0.57.
- **Regularization closes the gap.** In `cnn-regularized` the two losses end close together (0.342 and 0.378), and the test accuracy rises by 2.3 points. With seeds 1 and 2, the gain is 2.2 and 2.6 points.
- **The same seed does not repeat exactly.** Some GPU operations are not deterministic: a second run gave 84.73% for the `cnn` and 87.09% for the `cnn-regularized`.

The best class is automobile (95.4%) and the worst is cat (72.0%). Cats and dogs are often confused with each other.

These are the wrong predictions of `cnn-regularized` with the highest confidence. Above each image are the class in the dataset, and the predicted one. The first one is a mistake in the dataset: the image shows a frog, but its label is cat.

![The 12 wrong predictions with the highest confidence](output/mistakes.png)

## Experiments to try

Change the settings at the top of `train_cifar10.py`, or the code where indicated, and predict the result before running each one:

1. **More epochs:** `EXPERIMENTS = ["cnn-regularized"]` and `EPOCHS = 40`. Does the validation loss keep falling?
2. **One regularization at a time:** `DROPOUT = 0.0` leaves only the augmentation. For only dropout, use `use_augmentation=False` in `train_model`. Which one helps more?
3. **No batch normalization:** remove the `nn.BatchNorm2d` layers from `conv_block`. What happens in the first epochs?
4. **A deeper network:** add a fourth convolutional block. Is the improvement worth the extra parameters?

## References

- [PyTorch tutorial: training a classifier](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
