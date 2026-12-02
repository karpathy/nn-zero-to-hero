"""namegen: a small character-level MLP for generating names (makemore-style)."""

from namegen.data import load_words, build_vocab, split_words, build_dataset
from namegen.model import NameModel
from namegen.train import train, split_loss
from namegen.sampling import (
    NameScore,
    next_char_logprobs,
    score_name,
    sample_name,
    char_ngrams,
    similarity,
    generate_novel_names,
)

__all__ = [
    "load_words", "build_vocab", "split_words", "build_dataset",
    "NameModel",
    "train", "split_loss",
    "NameScore", "next_char_logprobs", "score_name", "sample_name",
    "char_ngrams", "similarity", "generate_novel_names",
]
