"""Vocabulary allocation rules over per-language span counts."""

import numpy as np

from common.utils import vocab
from common.utils.vocab import TokenFreqByLang, VocabEntries
from systems.tokenization.fair_vocab import select
from systems.tokenization.vocab_alloc.names import ALLOCATIONS

REFERENCE_RULES = ("balanced",)  # the extraction default, not a grid cell


def _index(token_freq: TokenFreqByLang):
    langs = sorted(token_freq)
    spans, lens, per_lang, _ = select._build_index(token_freq, langs)
    return langs, spans, per_lang


def _ranked(ids: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """A language's span ids, most frequent first, ties by byte order."""
    return ids[np.lexsort((ids, -counts))]


def unconstrained_spans(token_freq: TokenFreqByLang, k: int) -> list[bytes]:
    """Top-k multi-byte spans by total count over all languages."""
    langs, spans, per_lang = _index(token_freq)
    k = min(k, len(spans))
    if k <= 0:
        return []
    total = np.zeros(len(spans), np.int64)
    for ids, counts in per_lang:
        total[ids] += counts  # span ids are unique within a language
    order = np.lexsort((np.arange(len(spans)), -total))[:k]
    return [spans[i] for i in order.tolist()]


def equal_share_spans(token_freq: TokenFreqByLang, k: int) -> list[bytes]:
    """Takes each language's top k // L spans, then tops up by turns until k distinct spans."""
    langs, spans, per_lang = _index(token_freq)
    k = min(k, len(spans))
    if k <= 0:
        return []
    ranked = [_ranked(ids, counts) for ids, counts in per_lang]
    quota = k // len(langs)
    chosen = np.zeros(len(spans), bool)
    order: list[int] = []
    for r in ranked:
        for i in r[:quota].tolist():
            if not chosen[i]:
                chosen[i] = True
                order.append(i)
    ptr = [min(quota, len(r)) for r in ranked]
    progressed = True
    while len(order) < k and progressed:
        progressed = False
        for l, r in enumerate(ranked):
            while ptr[l] < len(r) and chosen[r[ptr[l]]]:
                ptr[l] += 1
            if ptr[l] < len(r):
                i = int(r[ptr[l]])
                chosen[i] = True
                order.append(i)
                ptr[l] += 1
                progressed = True
                if len(order) == k:
                    break
    return [spans[i] for i in order]


def select_spans(token_freq: TokenFreqByLang, k: int, allocation: str, fair_target: str = "tokens") -> list[bytes]:
    """Returns the k spans of one allocation rule."""
    if allocation == "unconstrained":
        return unconstrained_spans(token_freq, k)
    if allocation == "equal_share":
        return equal_share_spans(token_freq, k)
    if allocation == "fair":
        return select.select_fair_spans(token_freq, k, fair_target)
    raise ValueError(f"unknown allocation {allocation!r} (known: {ALLOCATIONS})")


def entries_for(token_freq: TokenFreqByLang, spans: list[bytes]) -> VocabEntries:
    """Returns [(span, total, per_lang)] sorted by total."""
    entries = []
    for span in spans:
        per_lang = {lang: c[span] for lang, c in token_freq.items() if c.get(span, 0) > 0}
        entries.append((span, sum(per_lang.values()), per_lang))
    entries.sort(key=lambda e: (-e[1], e[0]))
    return entries


def allocate(token_freq: TokenFreqByLang, k: int, allocation: str, fair_target: str = "tokens") -> VocabEntries:
    """Returns the vocabulary entries of one rule."""
    if allocation == "balanced":
        return vocab.vocab_with_stats_balanced(token_freq, k, k // len(token_freq) if token_freq else 0)
    return entries_for(token_freq, select_spans(token_freq, k, allocation, fair_target))
