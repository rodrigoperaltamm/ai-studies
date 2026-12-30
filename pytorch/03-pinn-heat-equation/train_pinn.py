"""Solve the 1D heat equation with a physics-informed neural network (PINN).

    du/dt = alpha * d2u/dx2      for 0 < x < 1 and 0 < t < 1
    u(x, 0) = sin(pi * x)        initial condition
    u(0, t) = u(1, t) = 0        boundary conditions

This script has what the exercise is about: the problem, the model, the loss
that contains the equation, the training loop and the evaluation. There is no
dataset: the network learns from the equation itself.

The supporting code (figures, files and a classic method to compare with) is in
helpers.py.

Run: python train_pinn.py
"""

import math
import time
from pathlib import Path

import torch
from torch import nn

import helpers

# ---------------------------------------------------------------- Settings ---

ALPHA = 0.1             # thermal diffusivity: how fast heat spreads
STEPS = 5000            # weight updates
EQUATION_POINTS = 1000  # random points per step where the equation is checked
CONDITION_POINTS = 200  # random points per step for each condition
CONDITION_WEIGHT = 10.0  # weight of the initial and boundary conditions in the loss
LEARNING_RATE = 2e-3    # initial size of each update; it decreases to zero
SEED = 0                # makes runs comparable

DEVICE = "cpu"  # the network is so small that a GPU is not needed; "cuda" uses it

OUTPUT_DIR = Path(__file__).parent / "output"


# ----------------------------------------------------------------- Problem ---

def initial_temperature(x):
    return torch.sin(math.pi * x)


def exact_solution(x, t):
    """Used only to measure the error, never to train."""
    return torch.exp(-ALPHA * math.pi**2 * t) * torch.sin(math.pi * x)


def sample_points():
    """Choose new random points: inside the domain (x, t), at t = 0 (x) and at both ends (t)."""
    x = torch.rand(EQUATION_POINTS, 1, device=DEVICE)
    t = torch.rand(EQUATION_POINTS, 1, device=DEVICE)
    x_initial = torch.rand(CONDITION_POINTS, 1, device=DEVICE)
    t_boundary = torch.rand(CONDITION_POINTS, 1, device=DEVICE)
    return x, t, x_initial, t_boundary


# ------------------------------------------------------------------- Model ---

class PINN(nn.Module):
    """Receives a position and a time, and returns the temperature there."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # Tanh instead of ReLU: the equation needs a second derivative, and
            # the second derivative of ReLU is zero.
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, x, t):
        return self.layers(torch.cat([x, t], dim=1))


# -------------------------------------------------------------------- Loss ---

def derivative(output, variable):
    """Derivative of the output with respect to an input, at every point.

    create_graph=True keeps the result differentiable, which is needed both for
    the second derivative and for training on a loss that contains derivatives.
    """
    return torch.autograd.grad(output, variable, torch.ones_like(output), create_graph=True)[0]


def equation_residual(model, x, t):
    """du/dt - alpha * d2u/dx2, which is zero wherever the equation is satisfied."""
    x, t = x.requires_grad_(), t.requires_grad_()
    u = model(x, t)
    du_dt = derivative(u, t)
    d2u_dx2 = derivative(derivative(u, x), x)
    return du_dt - ALPHA * d2u_dx2


def loss_terms(model, x, t, x_initial, t_boundary):
    """Return three mean squares, which answer three questions."""
    # 1. Equation: does the network obey the heat equation inside the domain?
    equation = equation_residual(model, x, t).pow(2).mean()

    # 2. Initial condition: is the temperature right at t = 0?
    u = model(x_initial, torch.zeros_like(x_initial))
    initial = (u - initial_temperature(x_initial)).pow(2).mean()

    # 3. Boundary conditions: is the temperature zero at both ends?
    left = model(torch.zeros_like(t_boundary), t_boundary)
    right = model(torch.ones_like(t_boundary), t_boundary)
    boundary = left.pow(2).mean() + right.pow(2).mean()

    return equation, initial, boundary


# -------------------------------------------------------------- Evaluation ---

def grid(n=101):
    """Positions and times of a regular grid. Rows are times, columns are positions."""
    axis = torch.linspace(0, 1, n, dtype=torch.float64)
    t, x = torch.meshgrid(axis, axis, indexing="ij")
    return x, t


def on_grid(function, x, t):
    """Apply a function of (x, t) columns to a whole grid."""
    columns = [values.reshape(-1, 1).float().to(DEVICE) for values in (x, t)]
    return function(*columns).detach().cpu().double().reshape(x.shape)


def relative_error(values, exact):
    return ((values - exact).norm() / exact.norm()).item()


# --------------------------------------------------------------------- Run ---

def main():
    torch.manual_seed(SEED)
    print(f"Device: {DEVICE}")

    model = PINN().to(DEVICE)
    print(f"Parameters: {helpers.count_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)

    x, t = grid()
    exact = exact_solution(x, t)

    history = []
    start = time.perf_counter()
    for step in range(1, STEPS + 1):
        equation, initial, boundary = loss_terms(model, *sample_points())
        # Without the conditions, u = 0 everywhere would satisfy the equation perfectly.
        loss = equation + CONDITION_WEIGHT * (initial + boundary)

        # The same steps as in exercise 01, now with a loss that contains derivatives.
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % max(STEPS // 100, 1) == 0:
            error = relative_error(on_grid(model, x, t), exact)
            history.append({"step": step, "equation": equation.item(), "initial": initial.item(),
                            "boundary": boundary.item(), "relative_error": error})
            if step == 1 or step % max(STEPS // 10, 1) == 0:
                print(f"Step {step:5d}  equation {equation.item():.2e}  initial {initial.item():.2e}  "
                      f"boundary {boundary.item():.2e}  relative error {error:.2%}")
    seconds = time.perf_counter() - start

    predicted = on_grid(model, x, t)
    residual = on_grid(lambda x, t: equation_residual(model, x, t), x, t)
    print(f"Relative error: {relative_error(predicted, exact):.3%}   Training time: {seconds:.0f}s")

    settings = {"alpha": ALPHA, "steps": STEPS, "equation_points": EQUATION_POINTS,
                "condition_points": CONDITION_POINTS, "condition_weight": CONDITION_WEIGHT,
                "lr": LEARNING_RATE, "seed": SEED}
    helpers.save_outputs(OUTPUT_DIR, settings, DEVICE, model, history, sample_points(),
                         predicted, exact, residual, seconds)


if __name__ == "__main__":
    main()
