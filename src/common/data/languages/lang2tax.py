"""Map lang_Script codes to Joshi et al.'s resource levels via Microsoft's lang2tax.txt."""

import functools
import os
import re
import unicodedata
from collections.abc import Iterable

import langcodes

_TAX_FILE = os.path.join(os.path.dirname(__file__), "lang2tax.txt")

_QUALIFIERS = {
    "standard", "western", "eastern", "northern", "southern", "central",
    "coastal", "north", "south", "east", "west", "upper", "lower", "greater",
}

# Each alias was verified individually against lang2tax.txt.
_MANUAL_ALIASES = {
    "ben_Beng": "bengali", "ben_Latn": "bengali",
    "pan_Guru": "eastern punjabi",
    "kac_Latn": "jingpho",
    "kir_Cyrl": "kirghiz",
    "tgl_Latn": "tagalog",
    "gil_Latn": "kiribati",
    "kal_Latn": "greenlandic",
    "ilo_Latn": "ilocano",
    "lug_Latn": "luganda",
    "nya_Latn": "chichewa",
    "bba_Latn": "bariba",
    "mas_Latn": "maasai",
    "taq_Latn": "tuareg", "taq_Tfng": "tuareg",
    "ijc_Latn": "ijo",
    "tzm_Tfng": "berber",
    "arh_Latn": "ika",
    "fuc_Latn": "fulfulde",
    "kmr_Latn": "kurdish (kurmanji)",
    "ckb_Arab": "kurdish (sorani)",
    # An English creole is not English: keep "liberian english" unresolved, not level 5 via the last-word fallback.
    "lir_Latn": "liberian english",
}


@functools.lru_cache(maxsize=None)
def _load_tax() -> dict[str, int]:
    cache: dict[str, int] = {}
    with open(_TAX_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "," not in line:
                continue
            name_part, level_part = line.rsplit(",", 1)
            name = name_part.strip().lower()
            level = int(level_part)
            cache[name] = level
            # Paren-stripped alias too, never overriding a distinct entry.
            if "(" in name:
                stripped = re.sub(r"[()]", "", name)
                stripped = re.sub(r"\s+", " ", stripped).strip()
                cache.setdefault(stripped, level)
    return cache


def _normalize(s: str) -> str:
    s = s.replace("ʼ", "'").replace("’", "'").replace("'", "").replace("-", " ")
    nfkd = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def _candidates(name: str) -> list[str]:
    """Return lookup keys in priority order (a set would depend on PYTHONHASHSEED)."""
    name = re.sub(r"\(.*?\)", "", name.lower()).strip()
    normalized = _normalize(name)
    ordered = [name, normalized]
    words = normalized.split()
    if len(words) > 1:
        if words[0] in _QUALIFIERS:
            ordered.append(" ".join(words[1:]))
        ordered.append(words[-1])
        ordered.append(words[0])
    seen = set()
    result = []
    for c in ordered:
        if c not in seen:
            seen.add(c)
            result.append(c)
    return result


def resolve(code: str) -> int | None:
    """Return the resource level (0-5) of a lang_Script code, or None."""
    tax = _load_tax()
    if code in _MANUAL_ALIASES:
        return tax.get(_MANUAL_ALIASES[code])
    if "_" not in code:
        return None
    lang, script = code.split("_", 1)
    try:
        name = langcodes.Language.get(f"{lang}-{script}").language_name()
    except Exception:  # noqa: BLE001  any langcodes error on a malformed code means unresolvable
        return None
    for cand in _candidates(name):
        if cand in tax:
            return tax[cand]
    return None


def load_resource_levels(codes: Iterable[str]) -> tuple[dict[str, int], list[str]]:
    """Return ({code: level}, unresolved codes)."""
    levels: dict[str, int] = {}
    unresolved: list[str] = []
    for code in codes:
        level = resolve(code)
        if level is None:
            unresolved.append(code)
        else:
            levels[code] = level
    return levels, unresolved
