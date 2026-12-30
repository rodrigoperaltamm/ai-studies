"""Build a small GPT from scratch and train it to write like Machado de Assis.

The model works one character at a time: given the previous characters, it
predicts the next one. The training text is four of his books, in the public
domain, downloaded from Project Gutenberg.

A bigram model, which sees only the last character, is trained first as a baseline.

The figures and numbers are saved in the output folder by helpers.py.

Run:  python train_gpt.py
Help: python train_gpt.py --help
"""

import argparse
import re
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import helpers

DEFAULT_DATA_DIR = Path.home() / ".cache" / "ai_studies"
OUTPUT_DIR = Path(__file__).parent / "output"
BOOKS = {
    55752: "Dom Casmurro",
    54829: "Memorias Posthumas de Braz Cubas",
    55682: "Quincas Borba",
    57001: "Papeis Avulsos",
}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_book(book_id, data_dir):
    """Download a book once, and return only its text."""
    path = data_dir / "gutenberg" / f"{book_id}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        request = urllib.request.Request(url, headers={"User-Agent": "ai-studies"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    text = path.read_text(encoding="utf-8-sig")
    # Project Gutenberg adds a header and a license around the book: remove both.
    match = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", text, re.DOTALL)
    return match.group(1).strip()


def load_data(data_dir):
    """Return the training and validation texts as numbers, plus the vocabulary."""
    books = [load_book(book_id, data_dir) for book_id in BOOKS]
    # Tokenization: here, each different character is one token.
    vocabulary = sorted(set("".join(books)))
    to_number = {character: i for i, character in enumerate(vocabulary)}

    # The last 10% of each book is held out to check the model on unseen text.
    train = "".join(book[: int(0.9 * len(book))] for book in books)
    validation = "".join(book[int(0.9 * len(book)):] for book in books)
    encode = lambda text: torch.tensor([to_number[c] for c in text])  # noqa: E731
    return encode(train), encode(validation), vocabulary


def get_batch(data, block_size, batch_size, device):
    """Pick random passages. The target is the same passage, one character ahead."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size, 1))
    window = data[starts + torch.arange(block_size + 1)].to(device)
    return window[:, :-1], window[:, 1:]


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
@dataclass
class Config:
    vocab_size: int
    block_size: int = 128  # how many previous characters the model can see
    n_layers: int = 4
    n_heads: int = 4
    n_embedding: int = 192  # size of the vector that represents each character
    dropout: float = 0.2


class Bigram(nn.Module):
    """Baseline: predicts the next character from the last one alone."""

    def __init__(self, config):
        super().__init__()
        self.block_size = 1
        self.table = nn.Embedding(config.vocab_size, config.vocab_size)

    def forward(self, tokens):
        return self.table(tokens)


class SelfAttention(nn.Module):
    """Lets each character collect information from the ones before it.

    Each position produces three vectors:
      query: what am I looking for?
      key:   what do I contain?
      value: what do I pass on, if I am chosen?
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.to_qkv = nn.Linear(config.n_embedding, 3 * config.n_embedding)
        self.output = nn.Linear(config.n_embedding, config.n_embedding)
        self.dropout = nn.Dropout(config.dropout)
        # Lower triangle of ones: position i may only look at positions 0 to i.
        # Without it, the model would see the answer it is supposed to predict.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        batch, length, channels = x.shape
        head_size = channels // self.n_heads

        # Several heads work in parallel, each free to look for something different.
        q, k, v = (
            part.view(batch, length, self.n_heads, head_size).transpose(1, 2)
            for part in self.to_qkv(x).chunk(3, dim=-1)
        )
        # How well each query matches each key. Dividing by the square root of the
        # size keeps the scores in a range where softmax still learns.
        scores = q @ k.transpose(-2, -1) / head_size**0.5
        scores = scores.masked_fill(~self.mask[:length, :length], float("-inf"))
        weights = scores.softmax(dim=-1)
        self.last_weights = weights.detach()  # kept only for the attention figure

        mixed = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, length, channels)
        return self.dropout(self.output(mixed))


class Block(nn.Module):
    """A transformer block: attention (collect), then a small network (process)."""

    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.n_embedding)
        self.attention = SelfAttention(config)
        self.norm2 = nn.LayerNorm(config.n_embedding)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.n_embedding, 4 * config.n_embedding),
            nn.GELU(),
            nn.Linear(4 * config.n_embedding, config.n_embedding),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        # Adding x back (residual connection) lets the gradient reach the first layers.
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embedding)
        # Attention ignores order, so the position has to be added to each character.
        self.position_embedding = nn.Embedding(config.block_size, config.n_embedding)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.n_embedding)
        self.to_logits = nn.Linear(config.n_embedding, config.vocab_size)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        return self.to_logits(self.norm(self.blocks(x)))


# ----------------------------------------------------------------------------
# Training and generation
# ----------------------------------------------------------------------------
def loss_of(model, inputs, targets):
    logits = model(inputs)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


@torch.no_grad()
def estimate_loss(model, data, args, device, batches=50):
    """Average over several random batches, because a single one is too noisy."""
    model.eval()
    losses = [loss_of(model, *get_batch(data, args.block_size, args.batch_size, device)).item()
              for _ in range(batches)]
    model.train()
    return sum(losses) / batches


@torch.no_grad()
def continue_texts(model, tokens, length, temperature):
    """Continue several texts, one per row, feeding each new character back into the model."""
    model.eval()
    for _ in range(length):
        logits = model(tokens[:, -model.block_size:])[:, -1]
        # Low temperature favors the most likely characters; high temperature takes risks.
        probabilities = (logits / temperature).softmax(dim=-1)
        # Draw at random according to the probabilities, instead of always taking the best.
        tokens = torch.cat([tokens, torch.multinomial(probabilities, 1)], dim=1)
    model.train()
    return tokens


def generate(model, vocabulary, prompt, length, temperature, device):
    """Continue a text, and return it with the prompt."""
    to_number = {character: i for i, character in enumerate(vocabulary)}
    unknown = sorted(set(prompt) - set(vocabulary))
    if unknown:
        raise ValueError(f"These characters are not in the training text: {unknown}")
    tokens = torch.tensor([[to_number[c] for c in prompt]], device=device)
    return helpers.decode(continue_texts(model, tokens, length, temperature)[0], vocabulary)


def train_model(name, model, data, steps, lr, args, device, vocabulary):
    train, validation = data
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    print(f"\n=== {name} ({sum(p.numel() for p in model.parameters()):,} weights) ===")
    start = time.perf_counter()
    history = []
    for step in range(steps + 1):
        printed = step % max(steps // 5, 1) == 0 or step == steps
        if printed or step % max(steps // 20, 1) == 0:
            history.append({
                "model": name, "step": step,
                "train_loss": round(estimate_loss(model, train, args, device), 4),
                "val_loss": round(estimate_loss(model, validation, args, device), 4),
                "sample": generate(model, vocabulary, "Capitú ", 80, 0.8, device) if printed else None,
            })
        if printed:
            print(
                f"Step {step:5d}  train loss {history[-1]['train_loss']:.3f}  "
                f"val loss {history[-1]['val_loss']:.3f}  ({time.perf_counter() - start:.0f}s)"
            )
            print(f"            {history[-1]['sample']!r}")
        if step == steps:
            break
        loss = loss_of(model, *get_batch(train, args.block_size, args.batch_size, device))
        optimizer.zero_grad()
        loss.backward()
        # Limits the size of an occasional very large update.
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model, history


def parse_args():
    parser = argparse.ArgumentParser(description="Train a small character-level GPT.")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128, help="characters the model can see")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is available")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_DATA_DIR / "mini_gpt.pt",
                        help="where to save the trained model")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="where to save figures and numbers")
    return parser.parse_args()


def main():
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # accents, also when the output goes to a file
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")

    train, validation, vocabulary = load_data(args.data_dir)
    print(f"Characters: {len(train):,} training, {len(validation):,} validation, {len(vocabulary)} different")
    config = Config(vocab_size=len(vocabulary), block_size=args.block_size)

    data = (train, validation)
    bigram, history = train_model("bigram", Bigram(config), data, args.steps // 3, 1e-2, args, device, vocabulary)
    gpt, gpt_history = train_model("mini-GPT", GPT(config), data, args.steps, args.lr, args, device, vocabulary)
    history += gpt_history

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(config), "vocabulary": vocabulary, "weights": gpt.state_dict()}, args.model_path)
    print(f"\nModel saved in {args.model_path}. Use generate.py to write more text.")

    settings = {"steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed, **asdict(config)}
    helpers.save_outputs(args.output_dir, settings, device, train, validation, vocabulary,
                         bigram, gpt, history, continue_texts)


if __name__ == "__main__":
    main()
