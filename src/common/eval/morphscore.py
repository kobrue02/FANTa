"""MorphScore (arXiv:2411.14198), re-implemented because the reference repo has no licence."""

from collections.abc import Callable, Mapping
from typing import Any

InduceSpansFn = Callable[[bytes], list[bytes]]
BOUNDARY_RULE = ("first gold boundary: items with one gold boundary (stem|affix, as in the reference's [pt1, rest] items) "
                 "are scored on it; with two (prefix|stem|suffix, no reference rule) the leftmost one is used")
TAG_MORPHSCORE = "morphscore_ud"


def gold_boundaries(word: str, morphs: list[str]) -> list[int] | None:
    """Return internal gold-morph byte offsets, or None unless >= 2 morphs rebuild the word."""
    if len(morphs) < 2 or "".join(morphs) != word:
        return None
    out, pos = [], 0
    for m in morphs[:-1]:
        pos += len(m.encode("utf-8"))
        out.append(pos)
    return out


def token_boundaries(spans: list[bytes], word: bytes) -> list[int] | None:
    """Return internal token byte offsets, or None if the spans do not rebuild the word."""
    if b"".join(spans) != word:
        return None
    out, pos = [], 0
    for s in spans[:-1]:
        pos += len(s)
        out.append(pos)
    return out


def _language(induce_fn: InduceSpansFn, words: Mapping[str, tuple[list[str], str]]) -> dict[str, Any]:
    kept = single = invalid = unusable = first_hits = hit_b = gold_b = pred_b = 0
    for word, (morphs, _source) in words.items():
        gold = gold_boundaries(word, morphs)
        if gold is None:
            unusable += 1
            continue
        raw = word.encode("utf-8")
        spans = induce_fn(raw)
        tok = token_boundaries(spans, raw)
        if tok is None:
            invalid += 1
        elif len(spans) == 1:
            single += 1  # Single-token words are excluded, as in the reference.
        else:
            kept += 1
            hits = set(gold) & set(tok)
            first_hits += gold[0] in hits
            hit_b, gold_b, pred_b = hit_b + len(hits), gold_b + len(gold), pred_b + len(tok)
    return {
        "morphscore": first_hits / kept if kept else None, "morphscore_all_boundaries": hit_b / gold_b if gold_b else None,
        "boundary_precision": hit_b / pred_b if pred_b else None, "kept": kept, "excluded_single_token": single,
        "invalid_spans": invalid, "unusable_gold": unusable, "n_items": len(words),
    }


def _macro(per_language: Mapping[str, Mapping[str, Any]], key: str) -> float | None:
    vals = [m[key] for m in per_language.values() if m[key] is not None]
    return sum(vals) / len(vals) if vals else None


def evaluate_morphscore(induce_fn_by_lang: Mapping[str, InduceSpansFn], gold: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Return MorphScore, boundary recall and boundary precision per language and as macro means."""
    per = {lang: _language(induce_fn_by_lang[lang], words) for lang, words in gold.items() if words and lang in induce_fn_by_lang}
    return {
        "per_language": per, "macro_mean": _macro(per, "morphscore"),
        "macro_mean_all_boundaries": _macro(per, "morphscore_all_boundaries"),
        "macro_mean_boundary_precision": _macro(per, "boundary_precision"),
        "kept": {lang: m["kept"] for lang, m in per.items()},
        "excluded": {lang: m["excluded_single_token"] for lang, m in per.items()},
        "boundary_rule": BOUNDARY_RULE,
    }


def sources_of(gold: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Return the word count per source tag of the scored gold."""
    out: dict[str, int] = {}
    for words in gold.values():
        for _morphs, tag in words.values():
            out[tag] = out.get(tag, 0) + 1
    return out


def wandb_log_dict(ms: Mapping[str, Any], prefix: str = "eval") -> dict[str, float]:
    """Return the macro and per-language MorphScore keys for W&B."""
    out = {f"{prefix}/morphscore/{lang}": m["morphscore"] for lang, m in ms["per_language"].items() if m["morphscore"] is not None}
    if ms.get("macro_mean") is not None:
        out[f"{prefix}/morphscore/macro"] = ms["macro_mean"]
    return out
