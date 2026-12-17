"""Fair vocabulary selection that repeatedly serves the language with the worst OOV share."""

import heapq
from dataclasses import dataclass

import numpy as np

from common.utils.vocab import TokenFreqByLang, VocabEntries

TARGETS = ("tokens", "bytes")


@dataclass(frozen=True)
class SharedRule:
    """Spans shared by at least min_langs languages are taken first, up to max_fraction of k."""

    min_langs: int = 5
    min_count: int = 1
    max_fraction: float = 0.1


def always_include_shared(min_langs: int, min_count: int, max_fraction: float) -> SharedRule:
    return SharedRule(min_langs, min_count, max_fraction)


def _weights(counts: np.ndarray, lens: np.ndarray, target: str) -> np.ndarray:
    return counts * lens if target == "bytes" else counts


def _build_index(token_freq: TokenFreqByLang, langs: list[str]):
    """Gives each multi-byte span an id in byte order and collects per-language counts."""
    distinct: set[bytes] = set()
    for lang in langs:
        distinct.update(s for s in token_freq[lang] if len(s) > 1)
    spans = sorted(distinct)
    del distinct
    span_id = {s: i for i, s in enumerate(spans)}
    lens = np.fromiter((len(s) for s in spans), dtype=np.int64, count=len(spans))
    per_lang, singles = [], []
    for lang in langs:
        items = [(span_id[s], c) for s, c in token_freq[lang].items() if len(s) > 1 and c > 0]
        per_lang.append((np.fromiter((i for i, _ in items), np.int64, len(items)),
                         np.fromiter((c for _, c in items), np.int64, len(items))))
        singles.append(sum(c for s, c in token_freq[lang].items() if len(s) == 1))
    return spans, lens, per_lang, singles


def _by_span(per_lang: list[tuple[np.ndarray, np.ndarray]], n_spans: int):
    """Groups all (language, count) occurrences by span in CSR form."""
    ids = np.concatenate([i for i, _ in per_lang])
    cnt = np.concatenate([c for _, c in per_lang])
    lg = np.concatenate([np.full(len(i), l, np.int32) for l, (i, _) in enumerate(per_lang)])
    order = np.argsort(ids, kind="stable")
    offsets = np.zeros(n_spans + 1, np.int64)
    np.cumsum(np.bincount(ids, minlength=n_spans), out=offsets[1:])
    return offsets, lg[order], cnt[order]


def select_fair_spans(
    token_freq: TokenFreqByLang,
    k: int,
    target: str = "tokens",
    shared: SharedRule | None = None,
    count_singles: bool = False,
) -> list[bytes]:
    """Picks k multi-byte spans, each time the best span of the language with the largest uncovered share."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    langs = sorted(token_freq)
    spans, lens, per_lang, singles = _build_index(token_freq, langs)
    n_spans, n_langs = len(spans), len(langs)
    k = min(k, n_spans)
    if not n_spans or k <= 0:
        return []
    offsets, occ_lang, occ_cnt = _by_span(per_lang, n_spans)
    ranked = []
    total = np.zeros(n_langs, np.float64)
    for l, (ids, cnt) in enumerate(per_lang):
        w = _weights(cnt, lens[ids], target)
        ranked.append(ids[np.lexsort((ids, -w))])
        total[l] = w.sum() + (singles[l] if count_singles else 0)
    covered = np.zeros(n_langs, np.float64)
    chosen = np.zeros(n_spans, bool)
    order: list[int] = []

    def take(i: int) -> None:
        chosen[i] = True
        order.append(i)
        a, b = offsets[i], offsets[i + 1]
        w = _weights(occ_cnt[a:b], lens[i], target)
        np.add.at(covered, occ_lang[a:b], w)

    if shared is not None:
        n_langs_of = np.diff(offsets)
        tot = np.add.reduceat(occ_cnt, offsets[:-1]) if len(occ_cnt) else np.zeros(n_spans, np.int64)
        cand = np.nonzero((n_langs_of >= shared.min_langs) & (tot >= shared.min_count))[0]
        cand = cand[np.lexsort((cand, -tot[cand], -n_langs_of[cand]))]
        for i in cand[: min(k, int(shared.max_fraction * k))]:
            take(int(i))

    ptr = [0] * n_langs
    version = [0] * n_langs
    heap = [(-(1 - covered[l] / total[l]), l, 0) for l in range(n_langs) if total[l] > 0 and len(ranked[l])]
    heapq.heapify(heap)
    while len(order) < k and heap:
        neg, l, ver = heapq.heappop(heap)
        if ver != version[l]:
            continue
        r = ranked[l]
        while ptr[l] < len(r) and chosen[r[ptr[l]]]:
            ptr[l] += 1
        if ptr[l] == len(r):
            continue
        i = int(r[ptr[l]])
        a, b = offsets[i], offsets[i + 1]
        touched = occ_lang[a:b]
        take(i)
        for t in touched.tolist():
            version[t] += 1
            if ptr[t] < len(ranked[t]):
                heapq.heappush(heap, (-(1 - covered[t] / total[t]), t, version[t]))
    if len(order) < k:
        # All languages fully covered: fill by global frequency.
        mass = np.zeros(n_spans, np.int64)
        np.add.at(mass, np.concatenate([i for i, _ in per_lang]), np.concatenate([c for _, c in per_lang]))
        mass[chosen] = -1
        rest = np.lexsort((np.arange(n_spans), -mass))[: k - len(order)]
        for i in rest.tolist():
            take(i)
    return [spans[i] for i in order]


def fair_vocab_with_stats(
    token_freq: TokenFreqByLang,
    k: int,
    target: str = "tokens",
    shared: SharedRule | None = None,
    count_singles: bool = False,
) -> VocabEntries:
    """Returns [(span, total, per_lang)] of the fairly selected spans, sorted by total."""
    chosen = select_fair_spans(token_freq, k, target, shared, count_singles)
    entries = []
    for span in chosen:
        per_lang = {lang: c[span] for lang, c in token_freq.items() if c.get(span, 0) > 0}
        entries.append((span, sum(per_lang.values()), per_lang))
    entries.sort(key=lambda e: (-e[1], e[0]))
    return entries
