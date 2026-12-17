"""Per-language compression, fertility and OOV shares on the mix held-out documents."""

import json
from collections.abc import Callable
from typing import Any

from common.utils import vocab as vocab_lib
from common.eval import metrics, reporting


def load_vocab_bytes(path: str) -> set[bytes]:
    """Return the spans of a vocab.json as bytes."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {vocab_lib.token_to_bytes(tok) for tok in (data["vocab"] if "vocab" in data else data)}


def evaluate_mix_heldout(induce_spans_fn_by_lang: dict[str, Callable[[bytes], list[bytes]]],
                         docs_by_lang: dict[str, list[str | bytes]], vocab: set[bytes] | None = None) -> dict[str, Any]:
    """Return per-language and macro metrics from corpus-level totals, with OOV shares if `vocab` is given."""
    per_lang: dict[str, dict[str, float]] = {}
    skipped = []
    for lang, docs in sorted(docs_by_lang.items()):
        fn = induce_spans_fn_by_lang.get(lang)
        if fn is None or not docs:
            skipped.append(lang)
            continue
        n_bytes = n_tokens = n_words = oov_tokens = oov_bytes = 0
        for doc in docs:
            raw = doc.encode("utf-8") if isinstance(doc, str) else bytes(doc)
            spans = fn(raw)
            n_bytes += len(raw)
            n_tokens += len(spans)
            n_words += reporting.word_count(doc)
            if vocab is not None:
                oov = [s for s in spans if s not in vocab]
                oov_tokens += len(oov)
                oov_bytes += sum(len(s) for s in oov)
        row: dict[str, float] = {"docs": len(docs), "bytes": n_bytes, "tokens": n_tokens, "words": n_words,
                                 "compression": metrics.compression_rate(n_bytes, n_tokens),
                                 "fertility": metrics.fertility(n_tokens, n_words)}
        if vocab is not None:
            row.update(oov_tokens=oov_tokens, oov_token_share=oov_tokens / n_tokens if n_tokens else 0.0,
                       oov_bytes=oov_bytes, oov_byte_share=oov_bytes / n_bytes if n_bytes else 0.0)
        per_lang[lang] = row
    macro = {f"mean_{k}": sum(r[k] for r in per_lang.values()) / len(per_lang)
             for k in ("compression", "fertility", "oov_token_share", "oov_byte_share")
             if per_lang and all(k in r for r in per_lang.values())}
    return {"per_language": per_lang, "macro": macro, "languages_without_tokenizer": skipped, "oov_vocab_size": len(vocab) if vocab is not None else None}


def wandb_log_dict(results: dict[str, Any], prefix: str = "eval/mix_heldout") -> dict[str, float]:
    out = {f"{prefix}/{k}": v for k, v in results["macro"].items()}
    for lang, row in results["per_language"].items():
        for k in ("compression", "fertility", "oov_token_share", "oov_byte_share"):
            if k in row:
                out[f"{prefix}/{k}/{lang}"] = row[k]
    return out
