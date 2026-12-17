"""Fairness and efficiency metrics shared by the tokenizers."""

import random
from collections.abc import Sequence
from typing import TypeVar

import numpy as np
import numpy.typing as npt

_T = TypeVar("_T")


def renyi_entropy(probs: npt.ArrayLike, alpha: float) -> float:
    """Return the Rényi entropy of a probability array without zeros."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.size == 0:
        return 0.0
    if abs(alpha - 1.0) < 1e-9:
        return float(-np.sum(probs * np.log(probs)))  # Shannon limit
    return float((1.0 / (1.0 - alpha)) * np.log(np.sum(probs**alpha)))


def renyi_efficiency(freqs: npt.ArrayLike, alpha: float = 2.5, vocab_size: int | None = None) -> float:
    """Return the Rényi entropy of the token distribution divided by log(vocab_size).

    Args:
        freqs: counts or probabilities per token type for one language.
        vocab_size: true vocab size; falling back to len(freqs) usually overstates efficiency.
    """
    freqs = np.asarray(list(freqs), dtype=np.float64)
    v = vocab_size if vocab_size is not None else freqs.size
    if v <= 1:
        return 0.0
    total = freqs.sum()
    if total <= 0:
        return 0.0
    probs = freqs[freqs > 0] / total
    return renyi_entropy(probs, alpha) / np.log(v)


def gini_coefficient(values: npt.ArrayLike) -> float:
    """Return the Gini coefficient of one scalar per language."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    n = values.size
    total = values.sum()
    if n == 0 or total <= 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * values) - (n + 1) * total) / (n * total))


def compression_rate(num_bytes: int, num_tokens: int) -> float:
    """Return bytes per token."""
    if num_tokens <= 0:
        return 0.0
    return num_bytes / num_tokens


def fertility(num_tokens: int, num_words: int) -> float:
    """Return corpus-level tokens per word."""
    if num_words <= 0:
        return 0.0
    return num_tokens / num_words


def _atomic_sequence_edit_distance(seq_a: Sequence[_T], seq_b: Sequence[_T]) -> int:
    """Return the Levenshtein distance treating each element as one symbol."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev = curr
    return prev[m]


def boundary_stability(spans_before: list[bytes], spans_after: list[bytes]) -> float:
    """Return 1 minus the normalized edit distance between two span sequences."""
    n, m = len(spans_before), len(spans_after)
    if n == 0 and m == 0:
        return 1.0
    if n == 0 or m == 0:
        return 0.0
    edit_distance = _atomic_sequence_edit_distance(spans_before, spans_after)
    return 1.0 - edit_distance / max(n, m)


def bootstrap_ci(
    outcomes: Sequence[float], n_resamples: int = 1000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) from a percentile bootstrap, zeros if empty."""
    n = len(outcomes)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = sum(outcomes) / n
    rng = random.Random(seed)
    resampled_means = [sum(rng.choices(outcomes, k=n)) / n for _ in range(n_resamples)]
    resampled_means.sort()
    alpha = (1 - ci) / 2
    low_idx = int(alpha * n_resamples)
    high_idx = min(n_resamples - 1, int((1 - alpha) * n_resamples))
    return point, resampled_means[low_idx], resampled_means[high_idx]


def ranks(x: np.ndarray) -> np.ndarray:
    """Return 1-based average ranks."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the Spearman rank correlation of two sequences."""
    return float(np.corrcoef(ranks(np.asarray(a)), ranks(np.asarray(b)))[0, 1])
