"""Loading names, building the vocabulary, splitting, and building (X, Y) datasets."""

import random

import torch


def load_words(path: str) -> list[str]:
    """Read one name per line."""
    with open(path) as f:
        return f.read().splitlines()


def build_vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Map characters to indices. '.' (start/end token) is always index 0."""
    chars = sorted(set(''.join(words)))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi['.'] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def split_words(words: list[str], seed: int = 42, train: float = 0.8, dev: float = 0.1):
    """Deterministic train/dev/test split.

    Shuffles a copy, so re-running never changes the split (unlike random.shuffle in place).
    """
    shuffled = random.Random(seed).sample(words, len(words))
    n1, n2 = int(train * len(words)), int((train + dev) * len(words))
    return shuffled[:n1], shuffled[n1:n2], shuffled[n2:]


def build_dataset(words: list[str], stoi: dict[str, int], block_size: int):
    """One example per character (plus the final '.'): X = previous block_size indices, Y = next index."""
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)
