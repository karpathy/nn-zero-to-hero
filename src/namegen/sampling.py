"""Scoring, sampling, and filtering generated names."""

import math
from collections import Counter
from typing import NamedTuple

import torch
import torch.nn.functional as F


class NameScore(NamedTuple):
    name: str     # without the trailing '.'
    nll: float    # total negative log-likelihood of the scored characters
    n: int        # number of characters scored (includes the final '.')

    @property
    def per_char(self) -> float:
        return self.nll / self.n if self.n else float('inf')

    @property
    def perplexity(self) -> float:
        return math.exp(self.per_char)


@torch.no_grad()
def next_char_logprobs(model, context: list[int]) -> torch.Tensor:
    """Log-probabilities over the vocabulary for the next character. Returns shape (vocab_size,)."""
    L = model(torch.tensor([context]), training=False)
    return F.log_softmax(L, dim=1)[0]


def score_name(model, name: str, score_first: bool = False) -> NameScore:
    """Score an existing name. By default the first character is not scored."""
    context, nll, n = [0] * model.block_size, 0.0, 0
    for i, ch in enumerate(name + '.'):
        ix = model.stoi[ch]
        if i > 0 or score_first:
            nll -= next_char_logprobs(model, context)[ix].item()
            n += 1
        context = context[1:] + [ix]
    return NameScore(name, nll, n)


def sample_name(model, g: torch.Generator, score_first: bool = False) -> NameScore:
    """Generate one name, scoring it as it is sampled."""
    context, nll, n, chars = [0] * model.block_size, 0.0, 0, []
    while True:
        logP = next_char_logprobs(model, context)
        ix = torch.multinomial(logP.exp(), num_samples=1, generator=g).item()
        if chars or score_first:          # chars is empty only on the first step
            nll -= logP[ix].item()
            n += 1
        context = context[1:] + [ix]
        if ix == 0:                       # '.' ends the name
            return NameScore(''.join(chars), nll, n)
        chars.append(model.itos[ix])


def char_ngrams(s: str, n: int = 3) -> set[str]:
    """Character n-grams with '.' padding, so beginnings and endings count as features."""
    padded = f'.{s}.'
    return {padded[i:i + n] for i in range(len(padded) - n + 1)}


def similarity(a: str, b: str, n: int = 3) -> float:
    """Jaccard similarity of character n-grams: 0 = nothing shared, 1 = identical."""
    A, B = char_ngrams(a, n), char_ngrams(b, n)
    return len(A & B) / len(A | B)


def generate_novel_names(model, count: int, max_perplexity: float, known: set[str],
                         g: torch.Generator, score_first: bool = False,
                         suffix_len: int = 2, max_per_suffix: int = 2,
                         max_similarity: float = 0.4, max_attempts: int = 100_000):
    """Sample until `count` new, varied names have perplexity below max_perplexity.

    Returns (names sorted by perplexity, attempts, rejection counts).
    """
    accepted: dict[str, NameScore] = {}
    suffix_counts: Counter = Counter()
    rejected: Counter = Counter()
    attempts = 0
    while len(accepted) < count and attempts < max_attempts:
        attempts += 1
        s = sample_name(model, g, score_first)
        suffix = s.name[-suffix_len:]
        if s.perplexity >= max_perplexity:
            rejected['too perplexing'] += 1
        elif s.name in known:
            rejected['already in names.txt'] += 1
        elif s.name in accepted:
            rejected['duplicate'] += 1
        elif suffix_counts[suffix] >= max_per_suffix:
            rejected['ending overused'] += 1
        elif any(similarity(s.name, a) > max_similarity for a in accepted):
            rejected['too similar'] += 1
        else:
            accepted[s.name] = s
            suffix_counts[suffix] += 1
    return sorted(accepted.values(), key=lambda s: s.perplexity), attempts, rejected
