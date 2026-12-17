"""Cross-lingual byte-length parity against an anchor language on raw input text."""

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Any


def _byte_len(text: str | bytes) -> int:
    return len(text.encode("utf-8")) if isinstance(text, str) else len(text)


def _short_code(lang: str) -> str:
    """Return the ISO code of a language key such as 'eng_Latn' or 'eng'."""
    return lang.split("_", 1)[0]


def _find_anchor_key(group: Mapping[str, Any], anchor_lang: str) -> str | None:
    """Return the key of `group` matching the anchor exactly or by short code, else None."""
    if anchor_lang in group:
        return anchor_lang
    for lang in group:
        if _short_code(lang) == anchor_lang:
            return lang
    from common.data.languages import lang_codes  # Canonical anchor ("en") also finds raw "eng"/"eng_Latn" keys.

    for lang in group:
        if lang_codes.normalize_key(lang) == anchor_lang:
            return lang
    return None


def compute_lang_parity_ratios(
    train_groups: list[dict[str, str | bytes]], anchor_lang: str = "eng"
) -> tuple[dict[str, float], str]:
    """Return (mean byte-length ratio to the anchor per language, anchor), 1.0 for unpaired languages."""
    lengths_by_lang = defaultdict(list)
    for group in train_groups:
        for lang, text in group.items():
            lengths_by_lang[lang].append(_byte_len(text))
    if not lengths_by_lang:
        raise ValueError(
            "train_groups is empty; cannot derive parity ratios from no data"
        )

    paired_anchor_lengths = defaultdict(list)
    paired_lang_lengths = defaultdict(list)
    anchor_found = False
    for group in train_groups:
        anchor_key = _find_anchor_key(group, anchor_lang)
        if anchor_key is None:
            continue
        anchor_found = True
        anchor_len = _byte_len(group[anchor_key])
        for lang, text in group.items():
            paired_anchor_lengths[lang].append(anchor_len)
            paired_lang_lengths[lang].append(_byte_len(text))

    anchor = anchor_lang if anchor_found else next(iter(lengths_by_lang))

    ratio_by_lang = {}
    for lang in lengths_by_lang:
        anchor_lens = paired_anchor_lengths.get(lang, [])
        lang_lens = paired_lang_lengths.get(lang, [])
        if anchor_lens and sum(anchor_lens) > 0:
            ratio_by_lang[lang] = (sum(lang_lens) / len(lang_lens)) / (
                sum(anchor_lens) / len(anchor_lens)
            )
        else:
            ratio_by_lang[lang] = 1.0
    return ratio_by_lang, anchor


def anchor_invariant_parity(ratio_by_lang: dict[str, float]) -> tuple[dict[str, float], float]:
    """Divide the ratios by their geometric mean and return (gm_relative, spread), so anchor choice cannot flip rankings."""
    positive = {lang: r for lang, r in ratio_by_lang.items() if r > 0}
    if not positive:
        return {}, 1.0

    gm = math.exp(sum(math.log(r) for r in positive.values()) / len(positive))
    gm_relative = {lang: r / gm for lang, r in positive.items()}
    spread = max(positive.values()) / min(positive.values())
    return gm_relative, spread
