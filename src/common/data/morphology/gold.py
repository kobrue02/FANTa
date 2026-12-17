"""One-time local preparation of the morphology gold data (MorphyNet, SIGMORPHON, UniMorph and opt-in extras)."""

import argparse
import hashlib
import json
import os
from collections.abc import Iterable
from typing import Any


from common.data.morphology import extra as gold_extra
from common.data.sources import github

# word -> (morphs, source)
GoldWords = dict[str, tuple[list[str], str]]

_REQUEST_TIMEOUT = 60

# Cap per language per source.
_MAX_WORDS_PER_LANG = 3000

# MorphyNet directory -> project lang_Script code
_MORPHYNET_LANGS = {
    "cat": "cat_Latn",
    "ces": "ces_Latn",
    "deu": "deu_Latn",
    "eng": "eng_Latn",
    "fin": "fin_Latn",
    "fra": "fra_Latn",
    "hun": "hun_Latn",
    "ita": "ita_Latn",
    "mon": "khk_Cyrl",
    "pol": "pol_Latn",
    "por": "por_Latn_braz1246",
    "rus": "rus_Cyrl",
    "spa": "spa_Latn",
    "swe": "swe_Latn",
}

# SIGMORPHON code -> project code; overrides MorphyNet for these 3.
_SIGMORPHON_LANGS = {"eng": "eng_Latn", "rus": "rus_Cyrl", "hun": "hun_Latn"}

# --sigmorphon-all: the 3 above stay overrides, the rest are added to MorphyNet's words.
# mon's train file is under data/surprise/.
_SIGMORPHON_ALL_LANGS = {
    **_SIGMORPHON_LANGS, "ces": "ces_Latn", "fra": "fra_Latn", "ita": "ita_Latn", "lat": "lat_Latn",
    "mon": "khk_Cyrl", "spa": "spa_Latn",
}
_SIGMORPHON_PATH_OVERRIDES = {"mon": "data/surprise/mon.word.train.tsv"}

# hbs derivational data is not ours.
_MORPHYNET_DERIVATIONAL_LANGS = dict(_MORPHYNET_LANGS)

SOURCE_TAG_SIGMORPHON = "sigmorphon2022segmentation"
SOURCE_TAG_DERIVATIONAL = "morphynet_derivational"

# Default words per language per source; --max-words overrides.
_DEFAULT_MAX_WORDS = {
    "morphynet": _MAX_WORDS_PER_LANG, "sigmorphon": _MAX_WORDS_PER_LANG,
    "morphynet_derivational": _MAX_WORDS_PER_LANG, "unimorph": _MAX_WORDS_PER_LANG,
    "sadilar": _MAX_WORDS_PER_LANG, "unisegments": _MAX_WORDS_PER_LANG, "morphscore": _MAX_WORDS_PER_LANG,
}

# UniMorph repo -> indigenous-panel code
_UNIMORPH_INDIGENOUS_LANGS = {"aym": "aym", "cni": "cni", "shp": "shp"}

_MORPHYNET_REPO = "kbatsuren/MorphyNet"
_MORPHYNET_BRANCH = "main"

# Non-uniform MorphyNet filenames.
_MORPHYNET_FILENAME_OVERRIDES = {
    "hun": ["hu.inflectional.segmentation.v1.tsv"],
    "por": ["pt.inflectional.v1.tsv"],
    "spa": ["spa.inflectional.v1.part1.tsv", "spa.inflectional.v1.part2.tsv"],
}

# Languages with no usable MorphyNet inflectional file.
_MORPHYNET_UNAVAILABLE = {
    "pol": "MorphyNet's pol/ directory has only pol.derivational.v1.tsv; no inflectional file exists",
    "rus": "MorphyNet's rus/ inflectional data is rus.inflectional.v1.zip (not a plain TSV); "
    "skipped since rus is already covered by sigmorphon",
}
_SIGMORPHON_REPO = "sigmorphon/2022SegmentationST"
_SIGMORPHON_BRANCH = "main"
_UNIMORPH_BRANCH = "main"


def _write_gold_jsonl(path: str, words: GoldWords) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for word, (morphs, source) in words.items():
            f.write(json.dumps({"word": word, "morphs": morphs, "source": source}, ensure_ascii=False) + "\n")


def _prepare_morphynet_language(
    src_code: str, request_timeout: int = _REQUEST_TIMEOUT, max_words: int = _MAX_WORDS_PER_LANG
) -> GoldWords:
    """Load one capped MorphyNet inflectional file, keeping rows whose segmentation rebuilds the form."""
    if src_code in _MORPHYNET_UNAVAILABLE:
        raise ValueError(_MORPHYNET_UNAVAILABLE[src_code])
    filenames = _MORPHYNET_FILENAME_OVERRIDES.get(src_code, [f"{src_code}.inflectional.v1.tsv"])
    lines: list[str] = []
    for filename in filenames:
        lines.extend(github.fetch_raw_lines(_MORPHYNET_REPO, _MORPHYNET_BRANCH, f"{src_code}/{filename}", request_timeout))
    words: GoldWords = {}
    for line in lines:
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        _lemma, inflected_form, _features, segmentation = parts
        if segmentation == "-" or inflected_form in words:
            continue
        morphs = [piece.strip("-") for piece in segmentation.split("|")]
        if "".join(morphs) != inflected_form:
            continue
        words[inflected_form] = (morphs, "morphynet")
        if len(words) >= max_words:
            break
    return words


def _prepare_morphynet(
    request_timeout: int = _REQUEST_TIMEOUT, max_words: int = _MAX_WORDS_PER_LANG
) -> tuple[dict[str, GoldWords], dict[str, str]]:
    """Return (gold_by_lang, errors); one dead source does not abort the others."""
    gold_by_lang: dict[str, GoldWords] = {}
    errors: dict[str, str] = {}
    for src_code, lang in _MORPHYNET_LANGS.items():
        try:
            gold_by_lang[lang] = _prepare_morphynet_language(src_code, request_timeout, max_words)
        except Exception as e:  # noqa: BLE001  one bad source must not abort the rest
            errors[src_code] = str(e)
    return gold_by_lang, errors


def _parse_sigmorphon_line(line: str) -> tuple[str, list[str]] | None:
    """Parse a 2 or 3 column SIGMORPHON line into (word, morphs), or None."""
    parts = line.split("\t")
    if len(parts) not in (2, 3):
        return None
    morphs = [m.strip() for m in parts[1].split(" @@") if m.strip()]
    return (parts[0], morphs) if morphs else None


def _prepare_sigmorphon_segmentation(
    request_timeout: int = _REQUEST_TIMEOUT, max_words: int = _MAX_WORDS_PER_LANG,
    all_languages: bool = False, concat_only: bool = False,
) -> tuple[dict[str, GoldWords], dict[str, str]]:
    """Load SIGMORPHON 2022 word-level train files, by default for eng, rus and hun.

    Args:
        concat_only: for the added languages, keep only rows whose morphs concatenate to the word.
    """
    langs = _SIGMORPHON_ALL_LANGS if all_languages else _SIGMORPHON_LANGS
    gold_by_lang: dict[str, GoldWords] = {}
    errors: dict[str, str] = {}
    for src_code, lang in langs.items():
        try:
            path = _SIGMORPHON_PATH_OVERRIDES.get(src_code, f"data/{src_code}.word.train.tsv")
            lines = github.fetch_raw_lines(_SIGMORPHON_REPO, _SIGMORPHON_BRANCH, path, request_timeout)
            words: GoldWords = {}
            for line in lines:
                parsed = _parse_sigmorphon_line(line)
                if parsed is None:
                    continue
                word, morphs = parsed
                if word in words or (concat_only and src_code not in _SIGMORPHON_LANGS and "".join(morphs) != word):
                    continue
                words[word] = (morphs, SOURCE_TAG_SIGMORPHON)
                if len(words) >= max_words:
                    break
            gold_by_lang[lang] = words
        except Exception as e:  # noqa: BLE001
            errors[src_code] = str(e)
    return gold_by_lang, errors


def _derivational_morphs(base: str, derived: str, affix: str, kind: str) -> list[str] | None:
    """Return base and affix in order, or None unless they concatenate to `derived`."""
    if not base or not affix or kind not in ("prefix", "suffix") or any(c.isspace() for c in derived):
        return None
    morphs = [base, affix] if kind == "suffix" else [affix, base]
    return morphs if "".join(morphs) == derived else None


def _derivational_sample_key(lang: str, word: str) -> bytes:
    return hashlib.sha1(f"{lang}\x00{word}".encode("utf-8")).digest()


def _prepare_morphynet_derivational(
    request_timeout: int = _REQUEST_TIMEOUT, max_words: int = _MAX_WORDS_PER_LANG
) -> tuple[dict[str, GoldWords], dict[str, str]]:
    """Load a uniform sha1 sample of derivational pairs (the files are grouped by affix, so first-N is biased)."""
    gold_by_lang: dict[str, GoldWords] = {}
    errors: dict[str, str] = {}
    for src_code, lang in _MORPHYNET_DERIVATIONAL_LANGS.items():
        try:
            lines = github.fetch_raw_lines(
                _MORPHYNET_REPO, _MORPHYNET_BRANCH, f"{src_code}/{src_code}.derivational.v1.tsv", request_timeout
            )
            rows: GoldWords = {}
            for line in lines:
                parts = line.split("\t")
                if len(parts) != 6:
                    continue
                base, derived, _pos_in, _pos_out, affix, kind = parts
                morphs = _derivational_morphs(base, derived, affix, kind)
                if morphs is not None and derived not in rows:
                    rows[derived] = (morphs, SOURCE_TAG_DERIVATIONAL)
            keep = sorted(rows, key=lambda w: _derivational_sample_key(lang, w))[:max_words]
            gold_by_lang[lang] = {w: rows[w] for w in keep}
        except Exception as e:  # noqa: BLE001
            errors[src_code] = str(e)
    return gold_by_lang, errors


def _align_unimorph_lemma_form(lemma: str, form: str) -> list[str]:
    """Approximate a morph split by longest common prefix or suffix, not a real segmentation."""
    i = 0
    while i < len(lemma) and i < len(form) and lemma[i] == form[i]:
        i += 1
    max_suffix = min(len(lemma) - i, len(form) - i)
    j = 0
    while j < max_suffix and lemma[len(lemma) - 1 - j] == form[len(form) - 1 - j]:
        j += 1
    prefix = form[:i]
    suffix = form[len(form) - j :] if j > 0 else ""
    middle = form[i : len(form) - j] if j > 0 else form[i:]
    morphs = [m for m in (prefix, middle, suffix) if m]
    return morphs if morphs else [form]


def _prepare_unimorph_indigenous(
    request_timeout: int = _REQUEST_TIMEOUT, max_words: int = _MAX_WORDS_PER_LANG,
) -> tuple[dict[str, GoldWords], dict[str, str]]:
    """Load aym, cni and shp UniMorph words keyed by inflected form."""
    gold_by_lang: dict[str, GoldWords] = {}
    errors: dict[str, str] = {}
    for repo_name, lang in _UNIMORPH_INDIGENOUS_LANGS.items():
        try:
            lines = github.fetch_raw_lines(
                f"unimorph/{repo_name}", _UNIMORPH_BRANCH, repo_name, request_timeout
            )
            words: GoldWords = {}
            for line in lines:
                parts = line.split("\t")
                if len(parts) != 3:
                    continue
                lemma, form, _tag = parts
                if not lemma or not form or form in words:
                    continue
                words[form] = (_align_unimorph_lemma_form(lemma, form), "unimorph_aligned_approx")
                if len(words) >= max_words:
                    break
            gold_by_lang[lang] = words
        except Exception as e:  # noqa: BLE001
            errors[repo_name] = str(e)
    return gold_by_lang, errors


_SOURCE_PREPARERS = {
    "morphynet": _prepare_morphynet,
    "sigmorphon": _prepare_sigmorphon_segmentation,
    "unimorph": _prepare_unimorph_indigenous,
    "morphynet_derivational": _prepare_morphynet_derivational,
    "sadilar": gold_extra.prepare_sadilar,
    "unisegments": gold_extra.prepare_unisegments,
    "morphscore": gold_extra.prepare_morphscore,
}
_DEFAULT_SOURCES = ("morphynet", "sigmorphon", "unimorph")
_APPLY_ORDER = ("morphynet", "sigmorphon", "unimorph", "morphynet_derivational", "sadilar", "unisegments", "morphscore")
_ADDITIVE_SOURCES = frozenset({"morphynet_derivational", "sadilar", "unisegments", "morphscore"})
METADATA_FILENAME = "source_metadata.json"
# SIGMORPHON replaces MorphyNet for these; other languages only gain words.
_SIGMORPHON_OVERRIDE_LANGS = frozenset(_SIGMORPHON_LANGS.values())


def _canonical(lang: str) -> str:
    from common.data.languages import lang_codes

    return lang_codes.normalize_key(lang) or lang


def _merge_source(
    gold_by_lang: dict[str, GoldWords], name: str, lang_words: dict[str, GoldWords], fill_existing: bool = True
) -> None:
    """Merge one source, replacing a language's words except for additive sources that only fill gaps.

    Args:
        fill_existing: False skips languages that already have gold.
    """
    for lang, words in lang_words.items():
        if not words:
            continue
        if not fill_existing and any(_canonical(k) == _canonical(lang) for k in gold_by_lang):
            continue
        additive = name in _ADDITIVE_SOURCES or (name == "sigmorphon" and lang not in _SIGMORPHON_OVERRIDE_LANGS)
        if additive and lang in gold_by_lang:
            for w, v in words.items():
                gold_by_lang[lang].setdefault(w, v)
        else:
            gold_by_lang[lang] = words


def _source_kwargs(name: str, caps: dict[str, int], opts: dict[str, Any]) -> dict[str, Any]:
    """Return extra preparer arguments, empty for legacy defaults so old test fakes keep working."""
    kw: dict[str, Any] = {}
    if caps[name] != _MAX_WORDS_PER_LANG:
        kw["max_words"] = caps[name]
    if name == "sigmorphon" and opts["sigmorphon_all"]:
        kw.update(all_languages=True, concat_only=opts["sigmorphon_concat_only"])
    if name == "sadilar":
        kw["concat_only"] = opts["new_concat_only"]
    if name == "unisegments":
        kw["include_noncommercial"] = opts["include_noncommercial"]
    if name == "morphscore":
        kw.update(min_words=opts["morphscore_min_words"], languages=opts["morphscore_langs"], sample=opts["morphscore_sample"])
    return kw


def prepare_morphology_gold(
    output_dir: str, sources: list[str] | None = None, request_timeout: int = _REQUEST_TIMEOUT,
    sigmorphon_all: bool = False, include_derivational: bool = False, sigmorphon_concat_only: bool = False,
    max_words: dict[str, int] | None = None, sadilar: bool = False, unisegments: bool = False, morphscore: bool = False,
    include_noncommercial: bool = False, new_concat_only: bool = False, morphscore_min_words: int = 100,
    morphscore_langs: list[str] | None = None, morphscore_fill_existing: bool = False, morphscore_sample: str = "uniform",
) -> dict[str, Any]:
    """Prepare the selected sources in fixed order and return {"languages", "errors"}."""
    os.makedirs(output_dir, exist_ok=True)
    source_names = list(sources) if sources else list(_DEFAULT_SOURCES)
    for flag, name in ((include_derivational, "morphynet_derivational"), (sadilar, "sadilar"),
                       (unisegments, "unisegments"), (morphscore, "morphscore")):
        if flag and name not in source_names:
            source_names.append(name)
    unknown = set(source_names) - set(_SOURCE_PREPARERS)
    if unknown:
        raise ValueError(f"unknown source(s) {sorted(unknown)}; choose from {sorted(_SOURCE_PREPARERS)}")
    caps = {**_DEFAULT_MAX_WORDS, **(max_words or {})}
    bad_caps = set(caps) - set(_DEFAULT_MAX_WORDS)
    if bad_caps:
        raise ValueError(f"unknown max_words source(s) {sorted(bad_caps)}; choose from {sorted(_DEFAULT_MAX_WORDS)}")
    opts = {
        "sigmorphon_all": sigmorphon_all, "sigmorphon_concat_only": sigmorphon_concat_only,
        "new_concat_only": new_concat_only, "include_noncommercial": include_noncommercial,
        "morphscore_min_words": morphscore_min_words, "morphscore_langs": morphscore_langs,
        "morphscore_sample": morphscore_sample,
    }

    gold_by_lang: dict[str, GoldWords] = {}
    all_errors: dict[str, dict[str, str]] = {}
    gold_extra.ORIGINS.clear()
    for name in _APPLY_ORDER:
        if name not in source_names:
            continue
        lang_words, errors = _SOURCE_PREPARERS[name](request_timeout, **_source_kwargs(name, caps, opts))
        _merge_source(gold_by_lang, name, lang_words, fill_existing=name != "morphscore" or morphscore_fill_existing)
        if errors:
            all_errors[name] = errors

    languages: dict[str, dict[str, Any]] = {}
    for lang, words in gold_by_lang.items():
        _write_gold_jsonl(os.path.join(output_dir, f"{lang}.jsonl"), words)
        any_source = next(iter(words.values()))[1]
        by_source: dict[str, int] = {}
        for _morphs, tag in words.values():
            by_source[tag] = by_source.get(tag, 0) + 1
        concat = sum(1 for w, (m, _t) in words.items() if "".join(m) == w)
        languages[lang] = {"num_words": len(words), "source": any_source, "sources": by_source, "num_concatenating": concat,
                           "licences": gold_extra.licences_of(by_source)}
    if any(n in source_names for n in ("sadilar", "unisegments", "morphscore")):
        _write_source_metadata(output_dir, languages)
    return {"languages": languages, "errors": all_errors}


def _write_source_metadata(output_dir: str, languages: dict[str, dict[str, Any]]) -> None:
    """Write word count, licence and origin per language and tag to source_metadata.json."""
    meta: dict[str, Any] = {"tags": gold_extra.SOURCE_INFO, "languages": {}}
    for lang, info in languages.items():
        meta["languages"][lang] = {
            tag: {"n_words": n, **({"licence": gold_extra.SOURCE_INFO[tag]["licence"], "origin": gold_extra.ORIGINS.get((lang, tag), "")}
                                   if tag in gold_extra.SOURCE_INFO else {})}
            for tag, n in info["sources"].items()
        }
    with open(os.path.join(output_dir, METADATA_FILENAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, sort_keys=True)


def load_morphology_gold(gold_dir: str, sources: Iterable[str] | None = None) -> dict[str, GoldWords]:
    """Load {gold_dir}/*.jsonl as {lang: GoldWords}, optionally filtered to `sources`."""
    keep = None if sources is None else set(sources)
    if not os.path.isdir(gold_dir):
        return {}
    gold_by_lang: dict[str, GoldWords] = {}
    for filename in sorted(os.listdir(gold_dir)):
        if not filename.endswith(".jsonl"):
            continue
        lang = filename[: -len(".jsonl")]
        words: GoldWords = {}
        with open(os.path.join(gold_dir, filename), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if keep is None or row["source"] in keep:
                    words[row["word"]] = (row["morphs"], row["source"])
        if keep is None or words:
            gold_by_lang[lang] = words
    return gold_by_lang


def _parse_max_words(text: str | None) -> dict[str, int] | None:
    """Parse 'morphynet=5000,...' into a dict; a plain number caps every source."""
    if not text:
        return None
    if text.strip().isdigit():
        return {k: int(text) for k in _DEFAULT_MAX_WORDS}
    out = {}
    for item in text.split(","):
        key, _, value = item.partition("=")
        out[key.strip()] = int(value)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-time download+convert of gold morphological segmentation data for common.eval.morphology."
    )
    parser.add_argument("--output-dir", type=str, default="data/morphology_gold")
    parser.add_argument(
        "--sources", type=str, default=None,
        help=f"comma-separated subset of sources to prepare (default: {','.join(_DEFAULT_SOURCES)}; all: {sorted(_SOURCE_PREPARERS)})",
    )
    parser.add_argument("--sigmorphon-all", action="store_true",
                        help="read every SIGMORPHON 2022 word-level language, adding to MorphyNet")
    parser.add_argument("--sigmorphon-concat-only", action="store_true",
                        help="with --sigmorphon-all: for the added languages keep only rows whose morphs concatenate to the word")
    parser.add_argument("--include-derivational", action="store_true",
                        help="add MorphyNet derivational words (tag morphynet_derivational; concatenating 2-morph rows only)")
    parser.add_argument("--extended", action="store_true",
                        help="--sigmorphon-all --sigmorphon-concat-only --include-derivational")
    parser.add_argument("--sadilar", action="store_true", help="SADiLaR NCHLT morphology for 9 South African languages (CC BY 4.0)")
    parser.add_argument("--unisegments", action="store_true",
                        help="UniSegments 1.0 (137 MB)")
    parser.add_argument("--morphscore", action="store_true",
                        help="MorphScore (CC BY-SA 4.0, up to 1.8 GB) for languages without other gold")
    parser.add_argument("--include-noncommercial", action="store_true",
                        help="allow CC BY-NC resources, research use only")
    parser.add_argument("--extended-plus", action="store_true",
                        help="--extended --sadilar --unisegments --morphscore")
    parser.add_argument("--new-concat-only", action="store_true", help="SADiLaR: drop canonical (non-concatenating) rows")
    parser.add_argument("--morphscore-min-words", type=int, default=100, help="skip MorphScore languages with fewer usable words")
    parser.add_argument("--morphscore-langs", type=str, default=None,
                        help="comma-separated MorphScore file names, overrides the default skip list")
    parser.add_argument("--morphscore-fill-existing", action="store_true",
                        help="also add MorphScore words to languages with other gold")
    parser.add_argument("--morphscore-sample", choices=("uniform", "frequency"), default="uniform")
    parser.add_argument("--max-words", type=str, default=None,
                        help="per-language cap: N for every source, or SRC=N,... (sources: %s)" % ",".join(_DEFAULT_MAX_WORDS))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    sources = args.sources.split(",") if args.sources else None
    plus = args.extended_plus
    summary = prepare_morphology_gold(
        args.output_dir, sources=sources, sigmorphon_all=args.sigmorphon_all or args.extended or plus,
        include_derivational=args.include_derivational or args.extended or plus,
        sigmorphon_concat_only=args.sigmorphon_concat_only or args.extended or plus, max_words=_parse_max_words(args.max_words),
        sadilar=args.sadilar or plus, unisegments=args.unisegments or plus, morphscore=args.morphscore or plus,
        include_noncommercial=args.include_noncommercial, new_concat_only=args.new_concat_only,
        morphscore_min_words=args.morphscore_min_words,
        morphscore_langs=args.morphscore_langs.split(",") if args.morphscore_langs else None,
        morphscore_fill_existing=args.morphscore_fill_existing, morphscore_sample=args.morphscore_sample,
    )
    for lang, info in sorted(summary["languages"].items()):
        print(f"  {lang} [{info['source']}]: {info['num_words']} words {info['sources']}, {info['num_concatenating']} concatenating")
    for source_name, errors in summary["errors"].items():
        for sub_key, err in errors.items():
            print(f"  FAILED {source_name}/{sub_key}: {err}")


if __name__ == "__main__":
    main()
