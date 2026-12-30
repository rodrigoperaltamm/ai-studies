"""Supporting code for train_gpt.py: analysis, figures and files.

Nothing here affects the training. save_outputs() writes to the output folder:

  training.png     losses during training, and loss by number of visible characters
  temperature.png  how the temperature changes the words of the generated text
  attention.png    how far back each layer looks
  history.csv      the losses during training
  results.json     settings, final results and samples of generated text

Each figure is also saved as a PDF.
"""

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, without opening windows
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent))  # plot_style.py is in the folder above
from plot_style import STYLE, add_symbols

plt.style.use(STYLE)

TEMPERATURES = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5]


def save_outputs(output_dir, settings, device, train, validation, vocabulary, bigram, gpt, history, continue_texts):
    """Analyze the trained models, and save every figure and number."""
    block_size = settings["block_size"]
    by_context = loss_by_context(gpt, validation, block_size, device)
    ngrams = ngram_losses(train, validation, len(vocabulary))
    print("Validation loss of counting, by visible characters:  "
          + "  ".join(f"{n}: {loss:.3f}" for n, loss in enumerate(ngrams)))
    print(f"Validation loss of the mini-GPT with {block_size} visible characters: {by_context[-1]:.3f}")
    temperatures = compare_temperatures(gpt, train, validation, vocabulary, device, continue_texts)
    for name, row in temperatures.items():
        print(f"Temperature {name:4s}  known words {row['known_words']:.1%}  "
              f"different words {row['different_words']:.1%}  copied passages {row['copied_passages']:.1%}")
    layers = attention_by_distance(gpt, validation, block_size, device)

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_training(history, by_context, ngrams, output_dir / "training.png")
    plot_temperatures(temperatures, output_dir / "temperature.png")
    plot_attention(layers, output_dir / "attention.png")
    save_numbers(history, {
        "settings": settings,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "characters": {"training": len(train), "validation": len(validation)},
        "weights": {"bigram": count_parameters(bigram), "mini-GPT": count_parameters(gpt)},
        "final_losses": {row["model"]: {"train": row["train_loss"], "val": row["val_loss"]} for row in history},
        "counting_val_loss_by_visible_characters": [round(loss, 4) for loss in ngrams],
        "mini_gpt_val_loss_by_visible_characters": [round(loss, 4) for loss in by_context],
        "temperatures": temperatures,
        "attention_by_distance": [[round(weight, 5) for weight in weights] for weights in layers],
        "samples": [{key: row[key] for key in ("model", "step", "sample")} for row in history if row["sample"]],
    }, output_dir)
    print(f"Figures and numbers saved in {output_dir}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def decode(tokens, vocabulary):
    return "".join(vocabulary[i] for i in tokens.tolist())


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
@torch.no_grad()
def loss_by_context(model, data, block_size, device, stride=8):
    """Average loss of the predictions made after seeing 1, 2, ... block_size characters."""
    model.eval()
    starts = torch.arange(0, len(data) - block_size, stride)
    total = torch.zeros(block_size, device=device)
    for part in starts.split(128):
        window = data[part[:, None] + torch.arange(block_size + 1)].to(device)
        logits = model(window[:, :-1])
        total += F.cross_entropy(logits.transpose(1, 2), window[:, 1:], reduction="none").sum(dim=0)
    return (total / len(starts)).tolist()


def ngram_losses(train, validation, vocab_size, longest=8):
    """Validation loss of models that only count what followed each sequence of characters.

    Returns one loss for each number of visible characters, from 0 to `longest`. A sequence
    that was rare in training says little, so its counts are mixed with the prediction from
    a sequence one character shorter (Witten-Bell smoothing).
    """
    def look_up(keys, values, wanted):
        position = torch.searchsorted(keys, wanted).clamp(max=len(keys) - 1)
        return torch.where(keys[position] == wanted, values[position], 0).double()

    probability = torch.full((len(validation) - longest,), 1 / vocab_size, dtype=torch.float64)
    losses = []
    for n in range(longest + 1):
        # Each sequence of n characters plus the next one becomes a single integer.
        powers = vocab_size ** torch.arange(n + 1)
        sequences, counts = (train.unfold(0, n + 1, 1) * powers).sum(dim=1).unique(return_counts=True)
        contexts, which = (sequences % vocab_size**n).unique(return_inverse=True)
        times_seen = torch.zeros(len(contexts), dtype=torch.long).index_add_(0, which, counts)
        different_next = torch.bincount(which)

        wanted = (validation.unfold(0, n + 1, 1) * powers).sum(dim=1)[longest - n:]
        count = look_up(sequences, counts, wanted)
        seen = look_up(contexts, times_seen, wanted % vocab_size**n)
        different = look_up(contexts, different_next, wanted % vocab_size**n)
        mixed = (count + different * probability) / (seen + different).clamp(min=1)
        probability = torch.where(seen > 0, mixed, probability)
        losses.append(-probability.log().mean().item())
    return losses


def words_of(text):
    return re.findall(r"[^\W\d_]+", text.lower())


def describe_text(texts, known_words, train_text, n_words=3000):
    """Measure if the words exist in the training books, how varied they are, and what was copied."""
    words = [word for text in texts for word in words_of(text)[1:-1]][:n_words]  # the ends may be cut
    passages = [text[i:i + 30] for text in texts for i in range(0, len(text) - 29, 30)]
    return {
        "known_words": round(sum(word in known_words for word in words) / len(words), 4),
        "different_words": round(len(set(words)) / len(words), 4),
        "copied_passages": round(sum(passage in train_text for passage in passages) / len(passages), 4),
    }


def compare_temperatures(model, train, validation, vocabulary, device, continue_texts, n_texts=64, length=320):
    train_text = decode(train, vocabulary)
    known_words = set(words_of(train_text))
    starts = torch.linspace(0, len(validation) - length, n_texts).long()
    real = [decode(validation[start:start + length], vocabulary) for start in starts]
    rows = {"real": describe_text(real, known_words, train_text)}
    for temperature in TEMPERATURES:
        prompt = torch.full((n_texts, 1), vocabulary.index("\n"), device=device)
        texts = [decode(row, vocabulary) for row in continue_texts(model, prompt, length, temperature)]
        rows[str(temperature)] = describe_text(texts, known_words, train_text)
    return rows


@torch.no_grad()
def attention_by_distance(model, data, block_size, device, n_texts=256):
    """How much each layer looks 0, 1, 2, ... characters back, from the last position."""
    model.eval()
    starts = torch.linspace(0, len(data) - block_size, n_texts).long()
    model(data[starts[:, None] + torch.arange(block_size)].to(device))
    # Average over the texts and the heads, then reverse the order: the last character comes first.
    return [block.attention.last_weights[:, :, -1].mean(dim=(0, 1)).flip(0).tolist() for block in model.blocks]


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_training(history, by_context, ngrams, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    bigram = [row for row in history if row["model"] == "bigram"]
    gpt = [row for row in history if row["model"] == "mini-GPT"]
    steps = [row["step"] for row in gpt]
    left.plot(steps, [bigram[-1]["val_loss"]] * len(steps), label="Bigram, validation")
    left.plot(steps, [row["train_loss"] for row in gpt], label="Mini-GPT, training")
    left.plot(steps, [row["val_loss"] for row in gpt], label="Mini-GPT, validation")
    left.set(xlabel="Step", ylabel="Loss")
    add_symbols(left)
    left.legend()
    right.plot(range(1, len(ngrams)), ngrams[1:], label="Counting")
    right.plot(range(1, len(by_context) + 1), by_context, label="Mini-GPT")
    right.set(xlabel="Visible characters", ylabel="Validation loss", xscale="log")
    ticks = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= len(by_context)]
    right.set_xticks(ticks, ticks)
    right.xaxis.minorticks_off()
    add_symbols(right)
    right.legend()
    save_figure(fig, path)


def plot_temperatures(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(2 * 5.0, 3.8))
    labels = [("known_words", "Known words (%)"), ("different_words", "Different words (%)")]
    for ax, (key, label) in zip(axes, labels):
        ax.axhline(100 * rows["real"][key], color="C0", label="Real text")
        ax.plot(TEMPERATURES, [100 * rows[str(t)][key] for t in TEMPERATURES], color="C1", marker="s", label="Mini-GPT")
        ax.set(xlabel="Temperature", ylabel=label)
    axes[0].legend()
    save_figure(fig, path)


def plot_attention(layers, path):
    fig, ax = plt.subplots(figsize=(1.4 * 5.0, 1.2 * 3.8))
    distances = range(1, len(layers[0]))
    for number, weights in enumerate(layers, 1):
        cumulative = 100 * torch.tensor(weights).cumsum(0)
        ax.plot(distances, cumulative[1:], label=f"Layer {number}")
    ax.set(xlabel="Distance (characters back)", ylabel="Attention up to there (%)", xscale="log", ylim=(0, 103))
    ticks = [n for n in (1, 2, 4, 8, 16, 32, 64, 127) if n <= len(distances)]
    ax.set_xticks(ticks, ticks)
    ax.xaxis.minorticks_off()
    add_symbols(ax)
    ax.legend(loc="lower right")
    save_figure(fig, path)


def save_figure(fig, path):
    """Save a PNG for the README and the report, and a vector PDF for LaTeX."""
    fig.savefig(path, dpi=150)
    # Without the date, the same figure always gives the same file.
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def save_numbers(history, results, output_dir):
    fields = ["model", "step", "train_loss", "val_loss"]
    with open(output_dir / "history.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    (output_dir / "results.json").write_text(text, encoding="utf-8")
