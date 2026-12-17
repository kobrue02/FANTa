"""Map every language-key convention in the repo to canonical mix codes, with a coverage CLI."""

import argparse
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import langcodes

from common.data.sources import corpora
from common.data.mix import fineweb2 as _fineweb2
from common.data.mix import opus100_docs as _opus100_docs

CANONICAL: tuple[str, ...] = tuple(corpora.PRETRAINING_LANGS)
_CANONICAL_SET = frozenset(CANONICAL)
KEYSET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "keysets")

# Only ambiguous and invalid give no key.
OK_STATUSES = ("exact", "mapped", "extension", "script_variant")

# Script of the mix's text per language; another script (romanized Hindi, Latin Serbian, ...) is a different
# writing system for the tokenizer and is not merged.
NATIVE_SCRIPTS: dict[str, frozenset[str]] = {
    code: frozenset({config.split("_", 1)[1]}) for code, config in _fineweb2.CODE_TO_CONFIG.items()
} | {"en": frozenset({"Latn"})}
NATIVE_SCRIPTS["zh"] = frozenset({"Hani", "Hans", "Hant"})
NATIVE_SCRIPTS["ja"] = frozenset({"Jpan", "Hira", "Kana", "Hrkt"})
NATIVE_SCRIPTS["ko"] = frozenset({"Kore", "Hang"})
NATIVE_SCRIPTS["wuu"] = frozenset({"Hani", "Hans", "Hant"})

# ISO 639-3 / FineWeb-2 config language -> mix code
_FW2_ALIAS: dict[str, str] = {config.split("_", 1)[0]: code for code, config in _fineweb2.CODE_TO_CONFIG.items()}

# Aliases langcodes cannot know because the mix picked a representative (cf. wikipedia.WIKI_CODE_OVERRIDES).
LANG_OVERRIDES: dict[str, str] = {
    "nb": "no", "nob": "no", "nor": "no", "sq": "als", "sqi": "als", "alb": "als", "tsk": "als",
    "que": "qu", "quy": "qu", "tgl": "tl", "fil": "tl", "zho": "zh", "chi": "zh", "cmn": "zh", "ara": "ar",
    "per": "fa", "fas": "fa", "pes": "fa", "msa": "ms", "may": "ms", "mon": "mn", "mlg": "mg", "swa": "sw",
}


@dataclass(frozen=True)
class KeyOverride:
    canonical: str | None  # None = ambiguous
    reason: str
    candidates: tuple[str, ...] = ()


# Whole-key overrides, compared lower-cased before any parsing.
KEY_OVERRIDES: dict[str, KeyOverride] = {
    "hbs": KeyOverride(None, "Serbo-Croatian macro code covers sr/hr/bs", ("sr", "hr", "bs")),
    "sh": KeyOverride(None, "Serbo-Croatian macro code covers sr/hr/bs", ("sr", "hr", "bs")),
    "kur": KeyOverride(None, "Kurdish macro code: Kurmanji (ku) or Sorani (ckb)", ("ckb",)),
    "ku": KeyOverride(None, "Kurdish macro code: Kurmanji or Sorani (ckb)", ("ckb",)),
    "mo": KeyOverride("ro", "deprecated Moldavian code"),
    "mol": KeyOverride("ro", "deprecated Moldavian code"),
    "ar-ma": KeyOverride("ary", "Moroccan Arabic is ISO 639-3 ary, not the mix's Standard Arabic"),
    "ar-eg": KeyOverride("arz", "Egyptian Arabic is ISO 639-3 arz, not the mix's Standard Arabic"),
}

_SCRIPT_LEN = 4


@dataclass(frozen=True)
class Parsed:
    lang: str
    script: str | None = None
    region: str | None = None
    variant: str | None = None


@dataclass(frozen=True)
class Resolution:
    raw: str
    canonical: str | None
    status: str
    in_mix: bool = False
    reason: str = ""
    candidates: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.canonical is not None


def parse_key(key: str) -> Parsed | None:
    """Split `lang[_-]Script[_-]REGION[_-]variant`, returning None if malformed."""
    parts = [p for p in key.replace("-", "_").split("_") if p]
    if not parts or not parts[0].isalpha() or not 2 <= len(parts[0]) <= 3:
        return None
    script = region = variant = None
    for p in parts[1:]:
        if len(p) == _SCRIPT_LEN and p.isalpha() and script is None:
            script = p.title()
        elif (len(p) == 2 and p.isalpha() or len(p) == 3 and p.isdigit()) and region is None:
            region = p.upper()
        elif variant is None:
            variant = p.lower()
        else:
            return None
    return Parsed(parts[0].lower(), script, region, variant)


@lru_cache(maxsize=None)
def _langcodes_forms(lang: str) -> tuple[str, str | None]:
    """Return (639-1 code if any, default script) of a language subtag."""
    try:
        std = langcodes.standardize_tag(lang).split("-")[0].lower()
        return std, langcodes.Language.get(std).maximize().script
    except Exception:  # noqa: BLE001  unknown subtags raise assorted errors and are kept as is
        return lang, None


def _mix_language(lang: str) -> str | None:
    """Return the mix code of a language subtag, or None."""
    if lang in _CANONICAL_SET:
        return lang
    for table in (_FW2_ALIAS, LANG_OVERRIDES):
        if lang in table:
            return table[lang]
    std = _langcodes_forms(lang)[0]  # 3 -> 2 letters only: macro collapsing would merge Cusco Quechua into Ayacucho.
    if std in _CANONICAL_SET:
        return std
    return LANG_OVERRIDES.get(std)


def normalize(key: str, source_hint: str | None = None) -> Resolution:
    """Map a raw key to a Resolution without raising; "opus100_pair" reads `en-af` as the non-English side."""
    raw = key
    key = key.strip()
    if source_hint == "opus100_pair":
        sides = [s for s in key.split("-") if s]
        non_en = [s for s in sides if s.lower() != "en"]
        if len(sides) != 2 or len(non_en) != 1:
            return Resolution(raw, None, "ambiguous", reason="not an English-pivot OPUS-100 pair")
        key = non_en[0]
    override = KEY_OVERRIDES.get(key.lower())
    if override is not None:
        if override.canonical is None:
            return Resolution(raw, None, "ambiguous", reason=override.reason, candidates=override.candidates)
        return Resolution(raw, override.canonical, "mapped", override.canonical in _CANONICAL_SET, override.reason)
    parsed = parse_key(key)
    if parsed is None:
        return Resolution(raw, None, "invalid", reason="not a lang[_Script][_region][_variant] key")
    mix = _mix_language(parsed.lang)
    if mix is not None:
        if parsed.script and parsed.script not in NATIVE_SCRIPTS.get(mix, frozenset({parsed.script})):
            return Resolution(raw, f"{mix}_{parsed.script}", "script_variant", False,
                              f"{mix} is {'/'.join(sorted(NATIVE_SCRIPTS[mix]))} in the mix; {parsed.script} kept apart")
        if mix == "ar" and parsed.region not in (None, "001"):
            return Resolution(raw, None, "ambiguous", reason="regional Arabic variety, not Standard Arabic", candidates=("ar",))
        return Resolution(raw, mix, "exact" if key == mix else "mapped", True)
    std, default_script = _langcodes_forms(parsed.lang)
    out = std
    if parsed.script and default_script and parsed.script != default_script:
        out += f"_{parsed.script}"
    if parsed.variant:
        out += f"_{parsed.variant}"
    return Resolution(raw, out, "extension", False, "language not in the mix")


def normalize_key(key: str, source_hint: str | None = None) -> str | None:
    """Return the canonical key, or None."""
    return normalize(key, source_hint).canonical


@dataclass
class NormalizationReport:
    """Record of what a reader normalised, including colliding keys."""

    resolutions: dict[str, Resolution] = field(default_factory=dict)
    collisions: list[tuple[str, str, str]] = field(default_factory=list)  # (canonical, kept raw, dropped raw)
    groups_seen: int = 0
    keys_dropped: Counter = field(default_factory=Counter)  # status -> occurrences in groups

    def status_counts(self) -> dict[str, int]:
        return dict(Counter(r.status for r in self.resolutions.values()))

    def excluded(self) -> dict[str, Resolution]:
        """Return raw keys with no canonical key, which join no fairness term."""
        return {k: r for k, r in self.resolutions.items() if not r.ok}

    def merged(self) -> dict[str, list[str]]:
        """Return canonical keys that several raw keys collapsed into."""
        by: dict[str, list[str]] = defaultdict(list)
        for k, r in self.resolutions.items():
            if r.canonical:
                by[r.canonical].append(k)
        return {c: sorted(ks) for c, ks in by.items() if len(ks) > 1}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_counts": self.status_counts(),
            "excluded": {k: {"status": r.status, "reason": r.reason, "candidates": list(r.candidates)}
                         for k, r in sorted(self.excluded().items())},
            "merged": self.merged(),
            "collisions": [list(c) for c in self.collisions],
            "groups_seen": self.groups_seen,
        }


_PRIORITY = {"exact": 0, "mapped": 1, "script_variant": 2, "extension": 2}


class Normalizer:
    """Caching normaliser for one reader that accumulates a NormalizationReport.

    Args:
        keep_extension: False drops non-mix languages from groups.
    """

    def __init__(self, source_hint: str | None = None, keep_extension: bool = True) -> None:
        self.source_hint = source_hint
        self.keep_extension = keep_extension
        self.report = NormalizationReport()

    def resolve(self, raw: str) -> Resolution:
        res = self.report.resolutions.get(raw)
        if res is None:
            res = normalize(raw, self.source_hint)
            self.report.resolutions[raw] = res
        return res

    def key(self, raw: str) -> str | None:
        res = self.resolve(raw)
        if not res.ok or (not self.keep_extension and not res.in_mix):
            return None
        return res.canonical

    def group(self, group: Mapping[str, Any]) -> dict[str, Any]:
        """Re-key a group canonically, dropping unusable keys and merging duplicates by priority."""
        self.report.groups_seen += 1
        chosen: dict[str, tuple[tuple[int, str], str]] = {}
        for raw in sorted(group):
            res = self.resolve(raw)
            canon = self.key(raw)
            if canon is None:
                self.report.keys_dropped[res.status if not res.ok else "not_in_mix"] += 1
                continue
            rank = (_PRIORITY[res.status], raw)
            if canon in chosen:
                kept = chosen[canon]
                loser = raw if rank > kept[0] else kept[1]
                self.report.collisions.append((canon, kept[1] if rank > kept[0] else raw, loser))
                if rank > kept[0]:
                    continue
            chosen[canon] = (rank, raw)
        return {canon: group[raw] for canon, (_, raw) in chosen.items()}


def mix_languages() -> list[str]:
    return list(CANONICAL)


def mix_languages_of(source: str) -> list[str]:
    """Return the mix languages a mix source provides."""
    if source == "fineweb2":
        return list(_fineweb2.LANGS)
    if source == "opus100_docs":
        return list(_opus100_docs.LANGS)
    if source == "fineweb_edu_en":
        return ["en"]
    if source in ("wikipedia",):
        return list(CANONICAL)
    raise KeyError(f"no language list for source {source!r}")


# --- coverage CLI

# source -> (key kind hint, offline key set); None needs --online or --keys.
_OFFLINE_KEYSETS = {"bouquet_test": "bouquet_test_stems.txt"}


def read_keyset(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def online_keysets() -> dict[str, tuple[str, list[str]]]:
    """Fetch live {source: (hint, keys)} listings of the parallel sources."""
    from common.data.sources import oldi_data

    out: dict[str, tuple[str, list[str]]] = {
        "oldi_seed": ("oldi", oldi_data._list_all_stems("openlanguagedata/oldi_seed", "seed")),
        "flores_dev": ("flores", oldi_data._list_all_stems("openlanguagedata/flores_plus", "dev")),
        "flores_devtest": ("flores", oldi_data._list_all_stems("openlanguagedata/flores_plus", "devtest")),
        "bouquet_dev": ("bouquet", oldi_data._list_all_stems("facebook/bouquet", "data/paragraph_level/dev", ext=".parquet")),
        "bouquet_test": ("bouquet", oldi_data._list_all_stems("facebook/bouquet", "data/paragraph_level/test", ext=".parquet")),
    }
    smol = {c for pair in corpora.list_smol_pairs() for c in pair.split("_", 1)}
    out["smol"] = ("smol", sorted(smol))
    out["opus100_bitext"] = ("opus100_pair", corpora.list_opus100_train_pairs())
    return out


def coverage(keysets: Mapping[str, tuple[str, Iterable[str]]]) -> dict[str, Any]:
    """Report per source which mix languages its keys cover and which merge or are excluded."""
    sources: dict[str, dict[str, Any]] = {}
    for name in ("fineweb2", "wikipedia", "opus100_docs", "fineweb_edu_en"):
        langs = mix_languages_of(name)
        sources[name] = {"covers": sorted(set(langs) & _CANONICAL_SET), "n_keys": len(langs), "merged": {}, "excluded": {},
                         "extension": [], "note": "claimed by the reader's own docstring, not re-checked" if name == "wikipedia" else ""}
    for name, (hint, keys) in keysets.items():
        n = Normalizer(hint)
        keys = list(keys)
        for k in keys:
            n.resolve(k)
        covers = sorted({r.canonical for r in n.report.resolutions.values() if r.ok and r.in_mix and r.canonical})
        sources[name] = {
            "covers": covers, "n_keys": len(keys), "merged": n.report.merged(),
            "excluded": {k: r.reason for k, r in n.report.excluded().items()},
            "extension": sorted(r.canonical for r in n.report.resolutions.values() if r.ok and not r.in_mix),  # type: ignore[type-var]
            "note": "",
        }
    return {"mix_languages": list(CANONICAL), "sources": sources}


def render_coverage(cov: Mapping[str, Any], unknown: Iterable[str] = ()) -> str:
    srcs = cov["sources"]
    names = list(srcs)
    lines = [f"mix languages: {len(cov['mix_languages'])}; sources: {', '.join(names)}",
             f"{'lang':8s}" + "".join(f"{n[:14]:>15s}" for n in names)]
    for lang in cov["mix_languages"]:
        lines.append(f"{lang:8s}" + "".join(f"{'x' if lang in srcs[n]['covers'] else '.':>15s}" for n in names))
    lines.append(f"{'TOTAL':8s}" + "".join(f"{len(srcs[n]['covers']):>15d}" for n in names))
    for n in names:
        s = srcs[n]
        lines.append(f"\n[{n}] {s['n_keys']} keys -> {len(s['covers'])} mix languages"
                     + (f" ({s['note']})" if s["note"] else ""))
        for canon, raws in sorted(s["merged"].items()):
            lines.append(f"  merged  {canon:8s} <- {', '.join(raws)}")
        if s["excluded"]:
            lines.append(f"  excluded (no canonical key, kept out of fairness terms): {len(s['excluded'])}")
            for k, why in sorted(s["excluded"].items()):
                lines.append(f"    {k}: {why}")
        if s["extension"]:
            lines.append(f"  {len(s['extension'])} non-mix keys (extension): {', '.join(s['extension'][:12])}"
                         + (" ..." if len(s["extension"]) > 12 else ""))
        missing = [lang for lang in cov["mix_languages"] if lang not in s["covers"]]
        lines.append(f"  mix languages not covered: {len(missing)}" + (f" ({', '.join(missing)})" if missing else ""))
    for name in unknown:
        lines.append(f"\n[{name}] UNKNOWN: key set needs the network (--online) or --keys {name}=<file>")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage", help="coverage of the mix's languages by every source's key set")
    c.add_argument("--online", action="store_true", help="also list OLDI/FLORES/BOUQuET/smol/OPUS-100 keys from the Hub")
    c.add_argument("--keys", action="append", default=[], metavar="SOURCE=FILE[:HINT]",
                   help="newline-separated key file for SOURCE")
    c.add_argument("--json-out", default=None)
    n = sub.add_parser("normalize", help="print the canonical key of each given key")
    n.add_argument("keys", nargs="+")
    args = p.parse_args(argv)
    if args.cmd == "normalize":
        for k in args.keys:
            r = normalize(k)
            print(f"{k:24s} -> {r.canonical!s:14s} {r.status:15s} {r.reason}")
        return
    keysets: dict[str, tuple[str, list[str]]] = {}
    for src, fname in _OFFLINE_KEYSETS.items():
        keysets[src] = ("bouquet", read_keyset(os.path.join(KEYSET_DIR, fname)))
    if args.online:
        keysets.update(online_keysets())
    for spec in args.keys:
        name, _, rest = spec.partition("=")
        path, _, hint = rest.partition(":")
        keysets[name] = (hint or name.split("_")[0], read_keyset(path))
    cov = coverage(keysets)
    known = set(keysets)
    unknown = [s for s in ("oldi_seed", "flores_dev", "flores_devtest", "bouquet_dev", "smol", "opus100_bitext") if s not in known]
    print(render_coverage(cov, unknown))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({**cov, "unknown_sources": unknown}, f, indent=1)


if __name__ == "__main__":
    main()


def script_of(key: str) -> str:
    """Return the script of a canonical key, or '?'."""
    return key.split("_", 1)[1] if "_" in key else "?"
