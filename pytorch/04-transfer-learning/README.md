# 04. Transfer learning with a pretrained ResNet

[`train_transfer.py`](train_transfer.py) teaches a network to tell two categories of photos apart with only 238 training examples. It starts from a ResNet-18 already trained on ImageNet, which has more than a million photos. [`predict.py`](predict.py) then classifies new photos.

| File | Content |
| --- | --- |
| [`train_transfer.py`](train_transfer.py) | What this exercise studies: photos, models, training loop and evaluation |
| [`predict.py`](predict.py) | Classifies new photos with the saved model |
| [`helpers.py`](helpers.py) | Supporting code: analysis, figures and files |
| [`output/`](output/) | Figures and numbers from the last run |
| [`report/`](report/) | Report in LaTeX, with the problem, the theory and the results: [PDF](report/report.pdf) |

## Run

Set up the environment first, as described in [Setup](../README.md#setup). Then, from the repository root:

```powershell
# Train with the sample photos (ants and bees, 47 MB download)
.venv\Scripts\python.exe pytorch\04-transfer-learning\train_transfer.py

# Classify new photos with the saved model
.venv\Scripts\python.exe pytorch\04-transfer-learning\predict.py photo1.jpg photo2.jpg
```

The figures and numbers are saved in `output/`, or in another folder with `--output-dir`. Each run replaces the files in this folder, and the saved model. To try another seed without replacing them, use `--seed 1 --output-dir other-folder --model-path other-folder\model.pt`. The [report](report/report.pdf) discusses the results, with the theory.

To build the report again, with a LaTeX distribution such as [MiKTeX](https://miktex.org/), run this twice in the `report` folder (the second time resolves the references):

```powershell
pdflatex --disable-installer -aux-directory=build report.tex
```

Both options exist only in MiKTeX. With TeX Live, leave them out. `--disable-installer` stops MiKTeX from trying to install packages during the build, which can make it wait forever. If a package is missing, install it first, with `mpm --install=NAME`. The look of the report comes from `academic-reports.sty`, in the same folder.

### Using your own photos

Create one folder per category, with at least 50 photos in each if possible, and pass the folder that contains them:

```text
my_photos/
├── cat/
└── dog/
```

```powershell
.venv\Scripts\python.exe pytorch\04-transfer-learning\train_transfer.py --photos-dir C:\path\to\my_photos
```

Keep the photos outside the repository, so that they are not published by accident. For the same reason, the figures and numbers of your own photos go to `.cache\ai_studies\photo_classifier` in the user folder, unless `--output-dir` says otherwise.

## The three experiments

| Name | Starting point | What is trained |
| --- | --- | --- |
| `scratch` | Random weights | Everything |
| `features` | Pretrained weights | Only the new last layer |
| `fine-tuning` | Pretrained weights | Everything, with a small learning rate |

## Key ideas

- **Why it works:** the first layers of an image network learn general patterns, such as edges, textures and shapes. They are useful for almost any photo, so they do not need to be learned again.
- **Replacing the last layer:** the original has 1,000 outputs, one per ImageNet category. The new one has one output per category of this problem.
- **Freezing:** frozen layers are not changed by the training. It is faster, and with few photos it also reduces overfitting.
- **Same preparation:** the photos must have the size and normalization used when the network was first trained.
- **Keeping the best epoch:** the saved weights come from the epoch with the lowest validation loss, which is not always the last one.
- **Loading safely:** a model file can hide code. `torch.load(..., weights_only=True)` refuses to run it.

## Results

With the default options (8 epochs) and the ant and bee photos (238 training, 59 validation, 100 test):

| Experiment | Trainable weights | Test accuracy |
| --- | --- | --- |
| `scratch` | 11,177,538 | 64% |
| `features` | 1,026 | **94%** |
| `fine-tuning` | 11,177,538 | **95%** |

![Training and validation losses of each experiment](output/training.png)

- **The pretrained weights make the difference.** The network is the same in the three cases, but from random weights it has too few photos to learn from.
- **Training 1,026 weights was enough.** With so few photos, adjusting all the layers brought no clear improvement.
- **Small differences mean little here.** With 100 test photos, each one is worth 1 point, so a difference of 2 or 3 points could be chance. The result of `scratch` also changes from run to run, between 56% and 69% with the same seed.
- **This problem is easier than it looks.** Ants and bees are already among the 1,000 ImageNet categories. The original network, with no new training, gets 97% of the test photos right.

## Experiments to try

1. Use your own photos. Which ones does the model get wrong, and why?
2. Run with other values of `--seed`, which also changes the split. How much do the results vary?
3. Increase the learning rate of `fine-tuning` from `1e-4` to `1e-2`. What happens to the pretrained knowledge?
4. Give `predict.py` a photo of something else, such as a car. It will still answer one of the known categories. How confident is it?

## References

- [PyTorch tutorial: transfer learning](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), the source of the sample photos
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), the ResNet paper
