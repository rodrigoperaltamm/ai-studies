# 00. Tensors: the basics of PyTorch

[`tensors.ipynb`](tensors.ipynb) covers what the other exercises take for granted: what a tensor is, how to work with it, and how PyTorch computes gradients. It ends by fitting a line to data, first by hand and then with the tools that [01. MNIST](../01-mnist/) uses.

| File | Content |
| --- | --- |
| [`tensors.ipynb`](tensors.ipynb) | What this exercise studies: explanations, code and output together |
| [`helpers.py`](helpers.py) | Supporting code: the two figures |
| [`output/`](output/) | Figures from the last run |

## Run

Set up the environment first, as described in [Setup](../README.md#setup). There is nothing to download.

**In VS Code**, with the [Jupyter extension](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter): open `tensors.ipynb`, choose `.venv` with **Select Kernel**, and run the cells one by one with `Shift+Enter`. This is the best way to study it, because each cell can be changed and run again.

**From the command line**, to run everything and save the outputs in the notebook, from the repository root:

```powershell
.venv\Scripts\jupyter-execute.exe --inplace pytorch\00-tensors\tensors.ipynb
```

It takes about 20 seconds, and also works without a GPU. Each run replaces the files in `output/`.

## How it works

| Section | Main idea |
| --- | --- |
| 1. Creating tensors | A tensor has a shape, a type and a device. |
| 2. Data types | Inputs and weights are `float32`, and class labels are `int64`. |
| 3. Shapes | The first dimension is the batch. `reshape` keeps the order of the numbers, and `permute` changes the order of the dimensions. |
| 4. Indexing | A comparison gives a mask, which can select or count values. |
| 5. Operations | `*` works element by element, and `@` is the matrix product. `dim` is the dimension that disappears. |
| 6. Broadcasting | Shapes are compared from right to left, and a size of 1 is repeated to match the other. |
| 7. Memory | A view shares its numbers with the original tensor, so changing one changes the other. |
| 8. CPU and GPU | Tensors in the same operation have to be on the same device. |
| 9. Autograd | `backward()` applies the chain rule to the recorded operations. Gradients accumulate until they are cleared. |
| 10. A first fit | The same fit three times, each time with more of the work done by PyTorch. |

Some cells cause an error on purpose, and print its message. These are the errors that appear most often in practice: shapes that do not match, tensors on different devices, and `numpy()` on a tensor that needs gradients.

## Results

### Fitting a line

The data are 200 points on the line $y = 3x + 2$, with noise. The three fits use learning rate 0.1 and 200 updates. Least squares gives the exact minimum, to compare with:

| Method | Slope | Intercept | Loss |
| --- | --- | --- | --- |
| Least squares (exact) | 3.0285 | 1.9762 | 0.10035 |
| Gradient by hand | 3.0285 | 1.9762 | 0.10035 |
| Gradient from autograd | 3.0285 | 1.9762 | 0.10035 |
| `nn.Module`, `DataLoader` and SGD, in batches of 20 | 3.0297 | 1.9932 | 0.10064 |

![Data with the fitted line, and distance from the minimum loss after each update](output/line_fit.png)

- **Autograd gives the same gradient as the formulas.** The largest difference in the 200 updates is 4.8e-07, which is rounding error.
- **Batches stop getting closer to the minimum.** Each batch gives a slightly different gradient, so the line keeps moving around the best one. In exchange, each update uses 10 times less data.
- **The best fit is not the true line.** The true line has a loss of 0.10126, higher than least squares, because the fit also follows some of the noise.

### CPU and GPU

Time of the product of two `[n, n]` matrices, on a GTX 1660 Ti Max-Q:

| $n$ | CPU (ms) | GPU (ms) |
| --- | --- | --- |
| 32 | 0.004 | 0.110 |
| 64 | 0.027 | 0.092 |
| 128 | 0.045 | 0.140 |
| 256 | 0.139 | 0.116 |
| 512 | 0.931 | 0.271 |
| 1,024 | 7.372 | 1.517 |
| 2,048 | 66.101 | 12.126 |
| 4,096 | 541.732 | 72.969 |

![Time of a matrix product on CPU and GPU, by matrix size](output/matmul_time.png)

- **The CPU is faster for small matrices, up to 128.** Starting work on the GPU takes longer than the product itself.
- **From 256 on, the GPU is faster.** At 4,096, it takes 73 ms instead of 542 ms, about 7 times less.

### A silent mistake

The mistake to remember is in section 6. With predictions of shape `[4, 1]` and targets of shape `[4]`, the subtraction gives a `[4, 4]` tensor. The predictions are all correct, but the loss is 2.5 instead of 0, and there is no error message. `nn.MSELoss` at least prints a warning, but a formula written by hand does not.

## Experiments to try

Predict the result before running each one:

1. **Learning rate:** in section 10, use `LEARNING_RATE = 0.01`, then `1.0` and `1.1`. Are 200 updates enough with the smallest one? What do the other two do to the loss?
2. **Batch size:** use `batch_size=1` in the `DataLoader`, then `200`. How does the curve of the loss change?
3. **Forgotten `zero_grad()`:** remove `optimizer.zero_grad()` from the last loop. What happens to the loss?
4. **The silent mistake:** in `LineData`, remove `unsqueeze(1)` from `y`. What line does the model learn, and what does PyTorch print?
5. **Another curve:** generate the data with $y = x^2$ and fit the same line. Which part of the error can no amount of training remove?

## References

- [PyTorch: Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch: Broadcasting semantics](https://pytorch.org/docs/stable/notes/broadcasting.html)
- [PyTorch: Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch: Tensor views](https://pytorch.org/docs/stable/tensor_view.html)
