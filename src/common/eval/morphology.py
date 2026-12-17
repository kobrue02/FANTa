"""MED and Consistency F1 morphology metrics after MorphBPE (arXiv:2502.00894, Sec 3.3)."""

import random
from collections.abc import Callable
from typing import TypedDict

from common.eval import metrics

InduceSpansFn = Callable[[bytes], list[bytes]]
InduceSpansFnByLang = dict[str, InduceSpansFn]
# {word: (gold_morphs, source label)}
GoldWordsByLang = dict[str, dict[str, tuple[list[str], str]]]


class MedResult(TypedDict):
    med: float
    n_words: int


class MorphologyResult(TypedDict):
    med: float
    consistency_f1: float
    precision: float
    recall: float
    n_words: int
    source: str | None


def morphological_edit_distance(gold_morphs: list[bytes], predicted_spans: list[bytes]) -> float:
    """Return the edit distance between gold morphs and predicted spans, normalized by the longer."""
    distance = metrics._atomic_sequence_edit_distance(gold_morphs, predicted_spans)
    denom = max(len(predicted_spans), len(gold_morphs))
    return distance / denom if denom else 0.0


def _boundary_positions(units: list[bytes]) -> set[int]:
    """Return the internal boundary offsets of the chunks forming one word."""
    positions = set()
    offset = 0
    for u in units[:-1]:
        offset += len(u)
        positions.add(offset)
    return positions


def morphological_consistency_f1(gold_and_predicted_by_word: dict[str, tuple[list[bytes], list[bytes]]]) -> dict[str, float]:
    """Return boundary precision, recall and F1 pooled over one language's words."""
    tp = fp = fn = 0
    for gold_morphs, predicted_spans in gold_and_predicted_by_word.values():
        gold_boundaries = _boundary_positions(gold_morphs)
        pred_boundaries = _boundary_positions(predicted_spans)
        tp += len(gold_boundaries & pred_boundaries)
        fp += len(pred_boundaries - gold_boundaries)
        fn += len(gold_boundaries - pred_boundaries)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def mean_med_by_lang(
    induce_spans_fn_by_lang: InduceSpansFnByLang,
    gold_words_by_lang: GoldWordsByLang,
    max_words_per_lang: int | None = None,
    seed: int = 0,
) -> dict[str, MedResult]:
    """Return mean MED per language, optionally on a uniform subsample, as a cheap in-training check."""
    rng = random.Random(seed)
    results: dict[str, MedResult] = {}
    for lang, gold_words in gold_words_by_lang.items():
        induce_fn = induce_spans_fn_by_lang.get(lang)
        if induce_fn is None or not gold_words:
            continue
        items = list(gold_words.items())
        if max_words_per_lang and len(items) > max_words_per_lang:
            items = rng.sample(items, max_words_per_lang)

        med_total = 0.0
        n_words = 0
        for word, (gold_morphs, _source) in items:
            gold_bytes = [m.encode("utf-8") for m in gold_morphs]
            predicted_spans = induce_fn(word.encode("utf-8"))
            med_total += morphological_edit_distance(gold_bytes, predicted_spans)
            n_words += 1
        results[lang] = {"med": med_total / n_words if n_words else 0.0, "n_words": n_words}
    return results


def evaluate_morphological_segmentation(
    induce_spans_fn_by_lang: InduceSpansFnByLang, gold_words_by_lang: GoldWordsByLang
) -> dict[str, MorphologyResult]:
    """Return MED and Consistency F1 per language present in both inputs."""
    results: dict[str, MorphologyResult] = {}
    for lang, gold_words in gold_words_by_lang.items():
        induce_fn = induce_spans_fn_by_lang.get(lang)
        if induce_fn is None or not gold_words:
            continue

        med_total = 0.0
        n_words = 0
        source: str | None = None
        gold_and_predicted_by_word: dict[str, tuple[list[bytes], list[bytes]]] = {}
        for word, (gold_morphs, word_source) in gold_words.items():
            source = word_source
            gold_bytes = [m.encode("utf-8") for m in gold_morphs]
            predicted_spans = induce_fn(word.encode("utf-8"))
            med_total += morphological_edit_distance(gold_bytes, predicted_spans)
            n_words += 1
            gold_and_predicted_by_word[word] = (gold_bytes, predicted_spans)

        consistency = morphological_consistency_f1(gold_and_predicted_by_word)
        results[lang] = {
            "med": med_total / n_words if n_words else 0.0,
            "consistency_f1": consistency["f1"],
            "precision": consistency["precision"],
            "recall": consistency["recall"],
            "n_words": n_words,
            "source": source,
        }
    return results
