"""Caches per-language span counts of the eval text and computes OOV numbers from them."""

from collections import Counter
from collections.abc import Callable
from typing import Any

from common.eval import metrics, reporting

CACHE_VERSION = 1
MACRO_KEYS = ("compression", "fertility", "oov_token_share", "oov_byte_share")


def _entry(induce: Callable[[bytes], list[bytes]], docs: list[str | bytes]) -> dict[str, Any]:
    counts: Counter[bytes] = Counter()
    n_bytes = n_words = n_tokens = span_bytes = 0
    for doc in docs:
        raw = doc.encode("utf-8") if isinstance(doc, str) else bytes(doc)
        spans = induce(raw)
        counts.update(spans)
        n_bytes += len(raw)
        n_tokens += len(spans)
        span_bytes += sum(len(s) for s in spans)
        n_words += reporting.word_count(doc)
    return {"docs": len(docs), "bytes": n_bytes, "tokens": n_tokens, "words": n_words, "span_bytes": span_bytes, "counts": counts}


def collect(induce: Callable[[bytes], list[bytes]], corpora: Any) -> dict[str, Any]:
    """Tokenizes every text of the corpora once and returns the span counts."""
    out: dict[str, Any] = {"version": CACHE_VERSION, "heldout": {}, "parallel": {}}
    for lang, docs in sorted(corpora.docs.items()):
        if docs:
            out["heldout"][lang] = _entry(induce, docs)
    for part, groups in corpora.parallel.items():
        by_lang: dict[str, list[str | bytes]] = {}
        for g in groups:
            for lang, text in g.items():
                by_lang.setdefault(lang, []).append(text)
        out["parallel"][part] = {lang: _entry(induce, docs) for lang, docs in sorted(by_lang.items())}
    return out


def oov_rows(entries: dict[str, dict[str, Any]], vocab: set[bytes]) -> dict[str, Any]:
    """OOV rows of one part for a given vocabulary, using the mix_heldout formulas."""
    per_lang: dict[str, dict[str, float]] = {}
    for lang, e in sorted(entries.items()):
        oov_tokens = oov_bytes = 0
        for span, c in e["counts"].items():
            if span not in vocab:
                oov_tokens += c
                oov_bytes += c * len(span)
        n_tokens, n_bytes = e["tokens"], e["bytes"]
        per_lang[lang] = {"docs": e["docs"], "bytes": n_bytes, "tokens": n_tokens, "words": e["words"],
                          "compression": metrics.compression_rate(n_bytes, n_tokens), "fertility": metrics.fertility(n_tokens, e["words"]),
                          "oov_tokens": oov_tokens, "oov_token_share": oov_tokens / n_tokens if n_tokens else 0.0,
                          "oov_bytes": oov_bytes, "oov_byte_share": oov_bytes / n_bytes if n_bytes else 0.0}
    macro = {f"mean_{k}": sum(r[k] for r in per_lang.values()) / len(per_lang) for k in MACRO_KEYS if per_lang}
    return {"per_language": per_lang, "macro": macro, "languages_without_tokenizer": [], "oov_vocab_size": len(vocab)}


def oov_for_vocab(cache: dict[str, Any], vocab: set[bytes]) -> dict[str, Any]:
    """OOV block of one cell, shaped like a tokenizer-eval result."""
    out: dict[str, Any] = {"eval_parts": {"mix_heldout": oov_rows(cache["heldout"], vocab)}, "oov_parts": {}}
    for part, entries in cache["parallel"].items():
        out["oov_parts"][part] = {"macro": oov_rows(entries, vocab)["macro"]}
    return out
