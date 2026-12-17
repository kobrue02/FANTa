"""Language-code grouping for Parity-aware BPE."""

import functools
from collections import defaultdict

import langcodes


@functools.lru_cache(maxsize=None)
def normalize_lang_code(code: str) -> str:
    """Maps a language code such as "en" or "eng_Latn" to ISO 639-3, or returns it unchanged."""
    try:
        return langcodes.Language.get(code).to_alpha3()
    except Exception:  # noqa: BLE001
        return code


def group_sentences_by_normalized_lang(
    sentences_by_lang: dict[str, list[str | bytes]],
) -> tuple[dict[str, list[str | bytes]], dict[str, list[str]]]:
    """Pools sentences by normalized code and also returns the raw codes behind each."""
    grouped: dict[str, list[str | bytes]] = defaultdict(list)
    sources: dict[str, list[str]] = defaultdict(list)
    for code, sentences in sentences_by_lang.items():
        norm = normalize_lang_code(code)
        grouped[norm].extend(sentences)
        sources[norm].append(code)
    return dict(grouped), dict(sources)
