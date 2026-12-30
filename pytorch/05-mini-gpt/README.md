# 05. Mini-GPT: writing like Machado de Assis

[`train_gpt.py`](train_gpt.py) builds a small GPT from scratch and trains it on four novels and story collections by Machado de Assis, in the original 19th-century spelling. [`generate.py`](generate.py) then writes new text. The architecture is the same idea behind large language models, with 1.8 million weights instead of billions.

| File | Content |
| --- | --- |
| [`train_gpt.py`](train_gpt.py) | What this exercise studies: text, models, training loop and generation |
| [`generate.py`](generate.py) | Writes new text with the saved model |
| [`helpers.py`](helpers.py) | Supporting code: analysis, figures and files |
| [`output/`](output/) | Figures and numbers from the last run |
| [`report/`](report/) | Report in LaTeX, with the problem, the theory and the results: [PDF](report/report.pdf) |

## Run

Set up the environment first, as described in [Setup](../README.md#setup). Then, from the repository root:

```powershell
.venv\Scripts\python.exe pytorch\05-mini-gpt\train_gpt.py
.venv\Scripts\python.exe pytorch\05-mini-gpt\generate.py --prompt "Capitú " --temperature 0.8
```

Training and analysis took about 5 minutes on a GTX 1660 Ti Max-Q. The books are in the public domain and are downloaded from [Project Gutenberg](https://www.gutenberg.org/) the first time.

The figures and numbers are saved in `output/`, or in another folder with `--output-dir`. Each run replaces the files in this folder, and the saved model. To try another seed without replacing them, use `--seed 1 --output-dir other-folder --model-path other-folder\model.pt`. The [report](report/report.pdf) discusses the results, with the theory.

To build the report again, with a LaTeX distribution such as [MiKTeX](https://miktex.org/), run this twice in the `report` folder (the second time resolves the references):

```powershell
pdflatex --disable-installer -aux-directory=build report.tex
```

Both options exist only in MiKTeX. With TeX Live, leave them out. `--disable-installer` stops MiKTeX from trying to install packages during the build, which can make it wait forever. If a package is missing, install it first, with `mpm --install=NAME`. The look of the report comes from `academic-reports.sty`, in the same folder.

## How it works

The task is always the same: given the previous characters, predict the next one. The text itself provides the answers, so no labels are needed.

| Part | What it does |
| --- | --- |
| Tokens | Each different character is a token (115 in these books). Large models use pieces of words instead. |
| Embedding | Represents each token as a vector that the training adjusts. |
| Position embedding | Tells the model where each character is, because attention alone ignores the order. |
| Self-attention | Lets each character collect information from the previous ones. |
| Mask | Hides the next characters. Without it, the model would see the answer during training. |
| Feed-forward network | Processes what the attention collected. |

**Self-attention in one paragraph:** each position produces a *query* (what am I looking for?), a *key* (what do I contain?) and a *value* (what do I pass on?). Comparing a query with all the previous keys gives a weight to each position, and the result is the average of the values with those weights. Several *heads* do this in parallel, each free to look for something different.

**Generating text:** the model gives a probability to each possible next character. One is drawn at random according to them, added to the text, and the process repeats.

## Results

The baseline is a **bigram** model, which sees only the last character. The mini-GPT sees up to 128.

| Model | Weights | Training loss | Validation loss |
| --- | --- | --- | --- |
| Bigram | 13,225 | 2.433 | 2.534 |
| Mini-GPT | 1,848,691 | 1.337 | **1.397** |

![Losses during training, and validation loss by number of visible characters](output/training.png)

The chart on the right adds a harder baseline, a model that counts which character follows each sequence. With up to 5 visible characters, it is as good as the mini-GPT. The advantage of the mini-GPT comes from using a longer context.

The same beginning, "Capitú ", continued at different stages of the training:

| Step | Validation loss | Text |
| --- | --- | --- |
| 0 | 4.970 | `Xr;I&tÈgÇ&3_vG_J6NçFGÓœ=j*ãîÁuBúG°»Tá!vÍNf)` |
| 600 | 1.781 | `negua primeiro precelo de casação. Padro` |
| 1,800 | 1.455 | `é um das algumas agradementes do marido. A recusa era pelo alienista,` |
| 3,000 | 1.397 | `não me admirava estar muito do meu professor de pennas.` |

It learns in layers: first which characters exist, then the shape of words, then real words, punctuation and short expressions. It does not learn meaning: the sentences look like Portuguese, but make no sense. The validation loss was still falling at the end, so more training would help a little.

### Temperature

| Temperature | Text |
| --- | --- |
| 0.3 | `era no ceu, e a cabeça da casa, e a carta do casamento da camara de Capitú era um pouco de meu carro de casa de padre Capitú,` |
| 0.8 | `disse-lhe um logar, da dada do Panho, porém, a quem outra de cousa de admiração. [...] e conversam a resua do padre, e não conversava.` |
| 1.5 | `[...] mas ainda aos beiços e comquando no conegos do Fvinalso, accordou-lhe que lheberás, tinhamos pelo assado, como sorAhás,` |

A low temperature is safe and repetitive (note how often `casa` and `Capitú` appear). A high one takes risks and invents words.

## Experiments to try

1. Train for longer, with `--steps 10000`. When does the validation loss stop falling?
2. Reduce the context with `--block-size 16`. What gets worse in the text?
3. Remove the mask from the attention. The loss falls a lot, but what happens to the generated text? Why?
4. Remove the position embedding. How much does the loss increase?
5. Train on another author, or on your own texts.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), the transformer paper
- Andrej Karpathy, [minGPT](https://github.com/karpathy/minGPT) and [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
