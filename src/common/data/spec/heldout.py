"""Held-out document positions under the PREFIX and legacy AFTER_USED layouts."""

import hashlib
import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from common.utils import bytes_utils

DEFAULT_HELDOUT_DOCS = 500


@dataclass(frozen=True)
class StreamRange:
    """Half-open [start, stop) of document positions; stop None is open-ended."""

    start: int
    stop: int | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or (self.stop is not None and self.stop < self.start):
            raise ValueError(f"invalid range [{self.start}, {self.stop})")

    def overlaps(self, other: "StreamRange") -> bool:
        a_end = float("inf") if self.stop is None else self.stop
        b_end = float("inf") if other.stop is None else other.stop
        return self.start < b_end and other.start < a_end

    def length(self) -> int | None:
        return None if self.stop is None else self.stop - self.start

    def __str__(self) -> str:
        return f"[{self.start}, {'inf' if self.stop is None else self.stop})"

def heldout_ranges(langs: Iterable[str], docs: int = DEFAULT_HELDOUT_DOCS) -> dict[str, StreamRange]:
    """PREFIX layout: [0, docs) for each language."""
    return {lang: StreamRange(0, docs) for lang in langs}


def after_used_ranges(used: Mapping[str, int], docs: int = DEFAULT_HELDOUT_DOCS) -> dict[str, StreamRange]:
    """Return the legacy held-out ranges following the `used` documents of the largest plan."""
    return {lang: StreamRange(n, n + docs) for lang, n in used.items()}


def largest_consumed(plans_used: Iterable[Mapping[str, int]]) -> dict[str, int]:
    """Return the maximum documents consumed per language over all plans and top-ups."""
    out: dict[str, int] = {}
    for used in plans_used:
        for lang, n in used.items():
            out[lang] = max(out.get(lang, 0), n)
    return out


def check_layout(heldout: Mapping[str, StreamRange], consumed: Mapping[str, Mapping[str, StreamRange]]) -> list[str]:
    """Return one line per (plan, language) where held-out overlaps consumed documents."""
    problems = []
    for label, per_lang in consumed.items():
        for lang, rng in per_lang.items():
            ho = heldout.get(lang)
            if ho is not None and ho.overlaps(rng):
                problems.append(f"{label}/{lang}: consumed {rng} overlaps held-out {ho}")
    return problems


def skip_json_payload(starts: Mapping[str, int]) -> dict[str, Any]:
    """Build the JSON that data_prep's --skip-docs-from and --heldout-from read."""
    return {"lang_counts": {lang: {"docs": int(n)} for lang, n in starts.items()}}


@dataclass(frozen=True)
class HeldoutDoc:
    source: str
    lang: str
    index: int
    text: str
    sha1: str


def collect(
    stream_factory: Callable[[str, str], Iterator[Mapping[str, Any]]],
    source: str,
    ranges: Mapping[str, StreamRange],
    max_doc_bytes: int | None = None,
) -> Iterator[HeldoutDoc]:
    """Read each language's range from `stream_factory(source, lang)` deterministically."""
    for lang in sorted(ranges):
        rng = ranges[lang]
        stream = stream_factory(source, lang)
        for i, group in enumerate(itertools.islice(stream, rng.start, rng.stop), start=rng.start):
            text = group[lang]
            if isinstance(text, str):
                text, _ = bytes_utils.truncate_to_max_bytes(text, max_doc_bytes)  # type: ignore[assignment]
            yield HeldoutDoc(source, lang, i, text, content_hash(text))  # type: ignore[arg-type]


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()
