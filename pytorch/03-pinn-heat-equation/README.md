# 03. PINN for the 1D heat equation

[`train_pinn.py`](train_pinn.py) trains a physics-informed neural network (PINN) to solve a differential equation, and compares it with the exact solution. There is no dataset: the network learns from the equation itself.

| File | Content |
| --- | --- |
| [`train_pinn.py`](train_pinn.py) | What this exercise studies: problem, model, loss with the equation, training loop and evaluation |
| [`helpers.py`](helpers.py) | Supporting code: figures, files and a classic method to compare with |
| [`output/`](output/) | Figures and numbers from the last run |
| [`report/`](report/) | Report in LaTeX, with the problem, the theory and the results: [PDF](report/report.pdf) |

## The problem

A bar of length 1 has a known initial temperature, and both ends are kept at zero. How does the temperature $u(x, t)$ change with time?

$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \qquad u(x, 0) = \sin(\pi x), \qquad u(0, t) = u(1, t) = 0$$

This case has an exact solution, used only to measure the error, never to train:

$$u(x, t) = e^{-\alpha \pi^2 t} \sin(\pi x)$$

## Run

Set up the environment first, as described in [Setup](../README.md#setup). Then, from the repository root:

```powershell
.venv\Scripts\python.exe pytorch\03-pinn-heat-equation\train_pinn.py
```

It runs on the CPU, because the network is very small, and takes about one minute.

The settings are constants at the top of `train_pinn.py`: `ALPHA`, `STEPS`, `EQUATION_POINTS`, `CONDITION_POINTS`, `CONDITION_WEIGHT`, `LEARNING_RATE`, `SEED`, `DEVICE` and `OUTPUT_DIR`. Set `DEVICE = "cuda"` to use the GPU.

Each run replaces the files in `output/`. To keep them, change `OUTPUT_DIR` first. The [report](report/report.pdf) discusses the results, with the theory.

To build the report again, with a LaTeX distribution such as [MiKTeX](https://miktex.org/), run this twice in the `report` folder (the second time resolves the references):

```powershell
pdflatex --disable-installer -aux-directory=build report.tex
```

Both options exist only in MiKTeX. With TeX Live, leave them out. `--disable-installer` stops MiKTeX from trying to install packages during the build, which can make it wait forever. If a package is missing, install it first, with `mpm --install=NAME`. The look of the report comes from `academic-reports.sty`, in the same folder.

## How it works

The network has three hidden layers with 32 units each, and 2,241 parameters. It receives a position and a time, and returns a temperature. At each step, the loss is computed at new random points, and adds three terms:

| Term | Question it answers |
| --- | --- |
| Equation | Does the network obey the heat equation at these points? |
| Initial condition | Is the temperature right at $t = 0$? |
| Boundary conditions | Is the temperature zero at both ends? |

![The random points of one training step](output/points.png)

- **Autograd is used in a new way.** In the previous exercises, it computed the gradient of the loss with respect to the weights. Here it also computes the derivatives of the output with respect to the inputs, $x$ and $t$, which are the ones in the equation.
- **The conditions are essential.** The equation alone has infinitely many solutions, including $u = 0$ everywhere. The conditions select the right one.
- **Tanh replaces ReLU.** The equation has a second derivative, and the second derivative of ReLU is zero, so a ReLU network could not learn it.

## Results

With the default settings ($\alpha = 0.1$, 5,000 steps, seed 0):

| Step | Relative error |
| --- | --- |
| 1 | 107.89% |
| 500 | 1.96% |
| 1,000 | 0.62% |
| 3,000 | 0.18% |
| 5,000 | **0.15%** |

The largest absolute error is 0.0023, for temperatures between 0 and 1.

![Exact solution, PINN, error and temperature profiles](output/solution.png)

- **The result does not depend on a lucky start.** With seeds 0, 1 and 2, the relative error is 0.148%, 0.162% and 0.179%.
- **Without the conditions, the network learns nothing useful.** With `CONDITION_WEIGHT = 0`, it becomes almost constant. It satisfies the equation almost perfectly, with an error of about 100%.
- **The weight of the conditions was a guess.** With a weight of 1, the mean relative error of the three seeds is a little smaller than with 10 (0.131% against 0.163%), but the largest error is worse. With 100, both are clearly worse.
- **A classic method wins here.** The script also solves the problem with finite differences: the relative error is 0.005% in about 0.2 seconds, against 0.15% in 48 seconds. PINNs become interesting for inverse problems, such as finding an unknown $\alpha$ from measurements, or when there are a few measurements to combine with the equation.

## Experiments to try

Change the settings at the top of `train_pinn.py`, and predict the result before running each one:

1. **Fewer points:** `EQUATION_POINTS = 50`. How much does the error grow?
2. **No second derivative:** replace `nn.Tanh()` with `nn.ReLU()` and confirm that it stops working.
3. **Faster diffusion:** `ALPHA = 1.0`. The temperature now decays almost to zero. What happens to the relative error?
4. **Two frequencies:** change the initial condition to $\sin(\pi x) + 0.5 \sin(3 \pi x)$, and update the exact solution. Each term decays at its own rate. The finite differences in `helpers.py` need the same initial condition.
5. **Inverse problem:** make $\alpha$ a trainable parameter, give the network some values of the exact solution, and check whether it finds $\alpha = 0.1$.

## References

- Raissi, Perdikaris and Karniadakis, [Physics-informed neural networks](https://doi.org/10.1016/j.jcp.2018.10.045), Journal of Computational Physics, 2019
- [PyTorch: automatic differentiation](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
