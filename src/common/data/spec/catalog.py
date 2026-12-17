"""Sources a data spec may name, with the facts validation and the loader need."""

from dataclasses import dataclass

from common.data.languages import lang_codes

# Legacy sources; specs naming one are rejected.
LEGACY_SOURCES = frozenset({
    "glot500", "bible_nlp", "pile", "olmo_mix", "fineweb_edu", "ccmatrix", "europarl", "un_pc", "tatoeba_mt",
    "indigenous_panel", "culturax", "synthetic",
})


@dataclass(frozen=True)
class SourceInfo:
    name: str
    kind: str  # "split": identified by an HF split name; "stream": by document positions.
    splits: frozenset[str]
    family: str  # Sources sharing a family share one underlying stream.
    unit: int = 1  # Positions per position of the family's base unit (16 pairs per OPUS-100 document).
    hint: str = "mix"  # lang_codes source_hint for its raw keys


SOURCES: dict[str, SourceInfo] = {
    "fineweb2": SourceInfo("fineweb2", "stream", frozenset({"train"}), "fineweb2"),
    "wikipedia": SourceInfo("wikipedia", "stream", frozenset({"train"}), "wikipedia"),
    "opus100_docs": SourceInfo("opus100_docs", "stream", frozenset({"train"}), "opus100", unit=16),
    "fineweb_edu_en": SourceInfo("fineweb_edu_en", "stream", frozenset({"train"}), "fineweb_edu_en"),
    "opus100": SourceInfo("opus100", "stream", frozenset({"train"}), "opus100", hint="opus100_pair"),
    "oldi_seed": SourceInfo("oldi_seed", "split", frozenset({"seed"}), "oldi_seed", hint="oldi"),
    "flores_plus": SourceInfo("flores_plus", "split", frozenset({"dev", "devtest"}), "flores_plus", hint="flores"),
    "bouquet": SourceInfo("bouquet", "split", frozenset({"dev", "test"}), "bouquet", hint="bouquet"),
    "smol": SourceInfo("smol", "split", frozenset({"all"}), "smol", hint="smol"),  # One file per pair, no splits.
}

_MIX_LIST_SOURCES = frozenset({"fineweb2", "wikipedia", "opus100_docs", "fineweb_edu_en"})


def source_info(source: str) -> SourceInfo:
    if source in LEGACY_SOURCES:
        raise KeyError(f"source {source!r} is legacy (scheduled for removal); the spec does not accept it")
    if source not in SOURCES:
        raise KeyError(f"unknown source {source!r}; choose from {sorted(SOURCES)}")
    return SOURCES[source]


def expand_languages(languages: "tuple[str, ...] | str", source: str) -> tuple[str, ...] | None:
    """Return canonical keys for a `languages` field ("@mix", "@mix:source"), None for "@all"."""
    if isinstance(languages, tuple):
        return languages
    if languages == "@all":
        return None
    if languages == "@mix":
        return tuple(lang_codes.CANONICAL)
    if languages.startswith("@mix:"):
        return tuple(lang_codes.mix_languages_of(languages.split(":", 1)[1]))
    if languages == "@source" and source in _MIX_LIST_SOURCES:
        return tuple(lang_codes.mix_languages_of(source))
    raise ValueError(f"languages must be a list of canonical keys, '@mix', '@mix:<source>', '@source' or '@all'; got {languages!r}")
