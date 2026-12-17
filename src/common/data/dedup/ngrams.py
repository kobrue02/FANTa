"""Word n-gram extraction for near-duplicate detection."""

import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)

DEFAULT_NGRAM_SIZE = 13  # 13-gram overlap, the GPT-3/PaLM contamination-report convention.


def normalize_words(text: str) -> list[str]:
    """Return the lowercased, punctuation-stripped words of a text."""
    return _WORD_RE.findall(text.lower())


def word_ngrams(text: str, n: int = DEFAULT_NGRAM_SIZE) -> set[str]:
    """Return the word n-grams of a text, or one n-gram if it is shorter than `n`."""
    words = normalize_words(text)
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
