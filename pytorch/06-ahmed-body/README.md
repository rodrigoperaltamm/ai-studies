# 06. Drag and lift of a simplified car

[`train_ahmed.py`](train_ahmed.py) predicts the drag and lift of a simplified car from six dimensions, after learning from 399 simulations. It is the first **regression** of the series: the network returns two quantities, and not a class.

| File | Content |
| --- | --- |
| [`train_ahmed.py`](train_ahmed.py) | What this exercise studies: data, standardization, baselines, model, training loop and evaluation |
| [`physics.py`](physics.py) | Formulas that turn the coefficients into forces and power |
| [`predict.py`](predict.py) | Predicts a new shape with the saved networks |
| [`helpers.py`](helpers.py) | Supporting code: figures and files |
| [`input/`](input/) | Tables of the dataset, with their source and licence |
| [`output/`](output/) | Figures and numbers from the last run |
| [`report/`](report/) | Report in LaTeX, with the problem, the theory and the results: [PDF](report/report.pdf) |

## The problem

The **Ahmed body** is a block with a rounded front and a slanted rear, used since 1984 to study the air flow around cars. The slant angle has a strong effect on the drag.

![Side view of six training cars, from the lowest to the highest drag](output/shapes.png)

The data come from [AhmedML](https://caemldatasets.org/ahmedml/), by Ashton et al., with 500 variations of this body. Each one was simulated with a hybrid RANS-LES method, on about 20 million cells. The network does in a moment what took about 48 hours on 288 processor cores, but only for shapes similar to the ones it has seen.

| | Quantity | Range |
| --- | --- | --- |
| Input | Body length | 800 to 1,200 mm |
| Input | Body height | 250 to 315 mm |
| Input | Body width | 300 to 500 mm |
| Input | Diameter of the front edges | 160 to 240 mm |
| Input | Length of the slanted surface | 86 to 314 mm |
| Input | Slant angle | 6 to 70° |
| Output | Drag coefficient, $C_d$ | 0.23 to 0.50 |
| Output | Lift coefficient, $C_l$ | -0.19 to 0.70 |

The complete dataset has 3 TB, with the flow around each car. This exercise needs only two tables and the list of splits, about 150 kB in total.

## Run

Set up the environment first, as described in [Setup](../README.md#setup). Then, from the repository root:

```powershell
# Train five networks
.venv\Scripts\python.exe pytorch\06-ahmed-body\train_ahmed.py

# Predict the original body, or change some of its dimensions
.venv\Scripts\python.exe pytorch\06-ahmed-body\predict.py
.venv\Scripts\python.exe pytorch\06-ahmed-body\predict.py --slant-angle 15 --speed 30
```

Training runs on the CPU, because the networks are very small, and takes less than one minute. Each run downloads the tables again and replaces the files in [`input/`](input/). Without a connection, it uses the copies that are there. The trained networks are saved in `.cache\ai_studies` in the user folder, outside the repository.

The settings are constants at the top of `train_ahmed.py`: `SPLIT`, `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `WEIGHT_DECAY`, `SEEDS`, `DEVICE`, `INPUT_DIR`, `MODEL_PATH` and `OUTPUT_DIR`. Each run replaces the files in `output/` and the saved networks. To keep them, change `OUTPUT_DIR` and `MODEL_PATH` first. The [report](report/report.pdf) discusses the results, with the theory.

To build the report again, with a LaTeX distribution such as [MiKTeX](https://miktex.org/), run this twice in the `report` folder (the second time resolves the references):

```powershell
pdflatex --disable-installer -aux-directory=build report.tex
```

Both options exist only in MiKTeX. With TeX Live, leave them out. `--disable-installer` stops MiKTeX from trying to install packages during the build, which can make it wait forever. If a package is missing, install it first, with `mpm --install=NAME`. The look of the report comes from `academic-reports.sty`, in the same folder.

## How it works

The training loop has the same four steps as in the [MNIST exercise](../01-mnist/README.md#how-it-works). The new ideas are:

- **Regression:** the loss is the mean squared error, the average of (prediction - target)². There is no accuracy. The results use the mean absolute error (MAE), and R², which is 1 for a perfect model and 0 for one that always gives the mean.
- **Standardization:** the inputs go from 6 (degrees) to 1,200 (mm). Each one is converted to mean 0 and standard deviation 1, and so are the two outputs. The means and deviations come only from the training cars.
- **Baselines:** a linear and a quadratic model, fitted by least squares. The network is only worth using if it beats them.
- **Several networks:** with so few cars, the seed matters. The script trains five networks and averages their predictions.
- **Known physics stays outside the network:** the coefficients describe the shape. The force also depends on size, speed and air, and its formula is known, so there is no need to learn it:

$$F_d = \tfrac{1}{2} \rho V^2 C_d A, \qquad P = F_d V$$

$A$ is the frontal area (width times height), and $P$ is the power needed to overcome the drag.

The split is the official one of the dataset: 400 cars for training, 50 for validation and 50 for the test. Run 500 has no dimensions in the table, which leaves 399 for training.

## Results

With 200 epochs, batch size 32, learning rate 0.01, weight decay 0.1 and seeds 0 to 4, on the 50 test cars:

| Model | MAE of $C_d$ | R² of $C_d$ | MAE of $C_l$ | R² of $C_l$ |
| --- | --- | --- | --- | --- |
| Always the mean | 0.0254 | -0.06 | 0.168 | 0.00 |
| Linear | 0.0302 | -0.16 | 0.128 | 0.27 |
| Quadratic | 0.0212 | 0.28 | 0.125 | 0.40 |
| One network (mean of 5) | 0.0123 | 0.64 | 0.047 | 0.84 |
| **Average of the 5 networks** | **0.0115** | **0.67** | **0.043** | **0.85** |

![Predicted and simulated values of the test cars](output/predictions.png)

- **The network has about half the error of the quadratic model for drag, and a third for lift.** The linear model is worse than the mean for drag, because drag does not simply rise or fall with the angle.
- **Most predictions are good, and a few are bad.** Three of the 50 cars cause 76% of the squared error of $C_d$. This is why the R² is not higher, although the average error is only 4% of $C_d$.
- **The validation was too optimistic.** There, the same average has an R² of 0.90 for $C_d$, but those cars were also used to choose the settings and the best epoch. The test cars played no part in these choices, so 0.67 is the fair number.
- **With 50 cars, R² is very uncertain.** Drawing the test cars again many times (bootstrap) gives a 95% interval from -0.18 to 0.91 for the R² of $C_d$. The MAE is more stable: 0.0075 to 0.0166.

### Where it fails

![Drag and lift of the training cars, by slant angle](output/data.png)

Between about 30° and 40°, the cars are in **two separate groups**. In one, the drag and lift keep rising with the angle. In the other, both are low. This is the known critical angle of the Ahmed body: below it, the air follows the slanted surface and forms strong vortices at its sides, and above it, the air separates. The change is a jump, and the angle where it happens depends on the other dimensions: with a longer slant or a narrower body, more cars stay in the high group.

A smooth network cannot reproduce a jump well, and the errors are there:

| Slant angle | Test cars | MAE of $C_d$ | MAE of $C_l$ |
| --- | --- | --- | --- |
| Less than 25° | 16 | 0.005 | 0.024 |
| 25° to 40° | 15 | 0.019 | 0.083 |
| 40° or more | 19 | 0.011 | 0.028 |

The largest error of the last group is a car with 40.0°, still at the edge of the jump.

![Error of each test car, by slant angle](output/errors.png)

### The original body

The original Ahmed body, with a slant of 25°, is not among the 499 cars. The paper of the dataset has its coefficients, which gives one more check:

| | $C_d$ | $C_l$ |
| --- | --- | --- |
| Average of the 5 networks | 0.284 | 0.366 |
| Simulation, with the mesh of the dataset | 0.285 | 0.343 |
| Wind tunnel experiment | 0.299 | 0.345 |

In air at 40 m/s, this $C_d$ gives a drag force of 30.5 N and a power of 1.2 kW.

![Predictions for the original body, changing only the slant angle](output/slant_sweep.png)

The curve rises to a peak near 34° and then falls, as expected. The line is the average of the networks, and the band goes from the lowest to the highest.

**When the networks agree, they can still be wrong.** For the test car with the largest error, they predict a $C_d$ between 0.355 and 0.402, and the simulation gives 0.290. The simulated $C_d$ is inside the band for only 22 of the 50 test cars. The band shows how much the result depends on the seed, and not how large the error is.

## Limits

- **It learns the simulation, not reality.** In the table above, the simulation is 0.014 below the experiment for $C_d$, more than the average error of the network. No amount of training can correct this.
- **It knows one family of shapes and one flow condition.** The simulations have a Reynolds number of 2.78 million, based on the length of the original body. In air, this is 40 m/s for a car one meter long. The coefficients of a real car would need other data.
- **It does not know when it is outside its range.** `predict.py` gives a warning if a dimension is outside the training data, but the network always gives an answer.
- **The ranges are not the ones in the paper.** The paper gives 10 to 60° and 150 to 250 mm for the slant. The table of the dataset has a wider range for both, and is what this exercise uses.

## Experiments to try

Change the settings at the top of `train_ahmed.py`, or the code where indicated, and predict the result before running each one:

1. **Fewer cars:** `SPLIT = "scarce"` trains with 66 cars, and the test is the same. How much does the error grow? Is the network still better than the quadratic model?
2. **The cars with the most drag:** `SPLIT = "high_drag"` keeps for the test the 100 cars with the highest drag force. Are the predictions too high or too low?
3. **No standardization:** remove `model.set_scales(x, y)`. The loss gets lower, but do the MAE and R² improve? Look at what `loss_fn` divides by.
4. **Hide the slant angle:** at the start of `forward`, add `x = x.clone()` and `x[:, 5] = 45`. How much of the result depends on this one dimension?
5. **Two networks for two groups:** train a classifier to say which group a car belongs to, and one network for each group. Do the large errors disappear?

## Data and licence

The tables are from the AhmedML dataset, by Neil Ashton, Danielle C. Maddix, Samuel Gundry and Parisa M. Shabestari, under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) licence. The copies in [`input/`](input/) come from [Hugging Face](https://huggingface.co/datasets/neashton/ahmedml), with no changes, and keep this licence: the MIT licence of the repository does not apply to them. The figures and numbers in `output/` were made from them for this exercise, and are under the same licence.

## References

- Ashton, Maddix, Gundry and Shabestari, [AhmedML: High-Fidelity Computational Fluid Dynamics Dataset for Incompressible, Low-Speed Bluff Body Aerodynamics](https://arxiv.org/abs/2407.20801), arXiv, 2024. Dataset: [10.57967/hf/5002](https://doi.org/10.57967/hf/5002)
- Ahmed, Ramm and Faltin, [Some Salient Features of the Time-Averaged Ground Vehicle Wake](https://doi.org/10.4271/840300), SAE Technical Paper 840300, 1984
- Meile, Brenn, Reppenhagen, Lechner and Fuchs, Experiments and numerical simulations on the aerodynamics of the Ahmed body, CFD Letters 3(1), 32-39, 2011. Its experiment is quoted from the paper of the dataset.
- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
