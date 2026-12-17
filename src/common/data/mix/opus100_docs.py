"""OPUS-100 sentence pairs grouped into pretraining documents keyed by the non-English language."""

from collections.abc import Iterator

import datasets as hf_datasets

REPO = "Helsinki-NLP/opus-100"
PAIRS_PER_DOC = 16
LANGS = [
    "af", "am", "ar", "as", "az", "be", "bg", "bn", "br", "bs", "ca", "cs",
    "cy", "da", "de", "el", "es", "et", "eu", "fa", "fi", "fr", "fy", "ga",
    "gd", "gl", "gu", "he", "hi", "hr", "hu", "hy", "id", "is", "it", "ja",
    "ka", "kk", "km", "kn", "ko", "ky", "li", "lt", "lv", "mg", "mk", "ml",
    "mn", "mr", "ms", "mt", "my", "ne", "nl", "no", "or", "pa", "pl", "pt",
    "ro", "ru", "si", "sk", "sl", "sr", "sv", "ta", "te", "tg", "th", "tr",
    "tt", "ug", "uk", "ur", "uz", "vi", "yi", "yo", "zh",
]


def config_for(lang: str) -> str:
    """Return the pair directory name, the two codes in alphabetical order."""
    return "-".join(sorted([lang, "en"]))


def stream_single(lang: str) -> Iterator[dict[str, str]]:
    """Stream documents of PAIRS_PER_DOC aligned pairs, keeping a final partial group."""
    if lang not in LANGS:
        raise KeyError(f"no OPUS-100 English pair for {lang!r}")
    lines: list[str] = []
    for i, row in enumerate(hf_datasets.load_dataset(REPO, name=config_for(lang), split="train", streaming=True), 1):
        tr = row["translation"]
        if tr.get("en") and tr.get(lang):
            lines += [tr["en"].strip(), tr[lang].strip()]
        if i % PAIRS_PER_DOC == 0 and lines:
            yield {lang: "\n".join(lines)}
            lines = []
    if lines:
        yield {lang: "\n".join(lines)}
