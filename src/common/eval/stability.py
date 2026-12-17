"""Boundary stability of induced spans under input perturbation, per language."""

from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from common.eval import metrics

if TYPE_CHECKING:
    import torch


def sequences_by_lang_from_groups(train_groups: list[Mapping[str, str | bytes]]) -> dict[str, list[str | bytes]]:
    """Regroup group texts into {lang: [text, ...]}."""
    sequences_by_lang: dict[str, list[str | bytes]] = defaultdict(list)
    for group in train_groups:
        for lang, text in group.items():
            sequences_by_lang[lang].append(text)
    return sequences_by_lang


def perturb_bytes(byte_seq: "str | bytes | torch.Tensor", rng: np.random.Generator, delete_frac: float = 0.1) -> bytes:
    """Return the bytes with a random `delete_frac` of positions deleted, at least one if possible."""
    if isinstance(byte_seq, str):
        raw = list(byte_seq.encode("utf-8"))
    elif hasattr(byte_seq, "detach"):
        raw = byte_seq.detach().cpu().tolist()
    else:
        raw = list(byte_seq)
    n = len(raw)
    if n <= 1:
        return bytes(raw)
    num_delete = min(max(1, int(round(n * delete_frac))), n - 1)  # keep >= 1 byte
    drop = set(rng.choice(n, size=num_delete, replace=False).tolist())
    return bytes(b for i, b in enumerate(raw) if i not in drop)


def sequence_stability(
    induce_spans_fn: Callable[[bytes], list[bytes]], text: str | bytes, rng: np.random.Generator, delete_frac: float = 0.1
) -> float:
    """Return the boundary stability of one sentence under random byte deletion."""
    original = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    spans_before = induce_spans_fn(original)
    perturbed = perturb_bytes(original, rng, delete_frac)
    if len(perturbed) == 0:
        return 1.0
    spans_after = induce_spans_fn(perturbed)
    return metrics.boundary_stability(spans_before, spans_after)


def stability_by_lang(
    induce_spans_fn_by_lang: dict[str, Callable[[bytes], list[bytes]]],
    sequences_by_lang: dict[str, list[str]],
    seed: int = 0,
    delete_frac: float = 0.1,
    num_samples: int = 15,
) -> dict[str, float]:
    """Return mean stability per language over up to `num_samples` random sequences."""
    rng = np.random.default_rng(seed)
    result = {}
    for lang, texts in sequences_by_lang.items():
        induce_fn = induce_spans_fn_by_lang.get(lang)
        if induce_fn is None or not texts:
            continue
        idx = rng.choice(len(texts), size=min(num_samples, len(texts)), replace=False)
        scores = [
            sequence_stability(induce_fn, texts[i], rng, delete_frac) for i in idx
        ]
        result[lang] = float(np.mean(scores))
    return result
