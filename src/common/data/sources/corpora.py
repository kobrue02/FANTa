"""Registry of the training text corpora behind stream_groups()."""

import json
from collections.abc import Callable, Iterator

import datasets as hf_datasets
from huggingface_hub import HfApi

from common.data.sources import synthetic
from common.data.sources import oldi_data
from common.data.mix import fineweb2 as _fineweb2
from common.data.mix import fineweb_edu_en as _fineweb_edu_en
from common.data.mix import opus100_docs as _opus100_docs
from common.data.mix import wikipedia as _wikipedia
from common.data.sources.streams import Group
from common.data.sources import streams

# Shape every source except "synthetic" yields.

PARALLEL_SOURCES = {"oldi_seed", "flores_dev"}
MONOLINGUAL_SOURCES = {"fineweb2", "wikipedia", "fineweb_edu_en", "opus100_docs"}
# Sources streamed per language, selected by --langs.
PER_LANGUAGE_SOURCES = {"fineweb2": _fineweb2, "wikipedia": _wikipedia, "fineweb_edu_en": _fineweb_edu_en, "opus100_docs": _opus100_docs}
BITEXT_SOURCES = {"smol", "opus100"}
ALL_SOURCES = sorted(PARALLEL_SOURCES | MONOLINGUAL_SOURCES | BITEXT_SOURCES | {"synthetic"})

SMOL_REPO = "google/smol"
OPUS100_REPO = "Helsinki-NLP/opus-100"

# BOUQuET languages that also have web text.
PRETRAINING_LANGS = [
    "af", "als", "am", "ar", "as", "az", "azb", "ba", "be", "bg", "bn", "bo",
    "br", "bs", "ca", "ce", "ceb", "ckb", "cs", "cy", "da", "de", "dv",
    "el", "en", "es", "et", "eu", "fa", "fi", "fr", "fy", "ga", "gd", "gl", "gom",
    "gu", "he", "hi", "hr", "ht", "hu", "hy", "id", "ilo", "is", "it", "ja",
    "jv", "ka", "kk", "km", "kn", "ko", "ky", "li", "lo", "lt", "lv", "mai",
    "mg", "min", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no",
    "or", "pa", "pl", "pt", "qu", "rm", "ro", "ru", "scn", "sd", "si", "sk",
    "sl", "so", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tl", "tr",
    "tt", "ug", "uk", "ur", "uz", "vi", "war", "wuu", "yi", "yo", "zh",
]

_CONFIG_BASED_BITEXT_REPOS = {"opus100": OPUS100_REPO}


def list_bitext_configs(source: str) -> list[str]:
    """Return the live opus100 pair-config names."""
    if source not in _CONFIG_BASED_BITEXT_REPOS:
        raise ValueError(
            f"{source!r} has no card_data configs; choose from {sorted(_CONFIG_BASED_BITEXT_REPOS)}"
        )
    info = HfApi().dataset_info(_CONFIG_BASED_BITEXT_REPOS[source])
    return sorted(c["config_name"] for c in info.card_data["configs"])


def list_opus100_train_pairs() -> list[str]:
    """Return opus100 pairs that have a train split (checked live, since some lack one)."""
    import datasets as hf_datasets

    return [
        pair for pair in list_bitext_configs("opus100")
        if "train" in hf_datasets.get_dataset_split_names(OPUS100_REPO, pair)
    ]


def list_smol_pairs() -> list[str]:
    """Return one canonical stem per smolsent pair from the live file listing."""
    files = HfApi().list_repo_files(SMOL_REPO, repo_type="dataset")
    prefix, suffix = "smolsent/", ".jsonl"
    stems = [f[len(prefix) : -len(suffix)] for f in files if f.startswith(prefix) and f.endswith(suffix)]
    by_pair: dict[frozenset[str], list[str]] = {}
    for stem in stems:
        a, b = stem.split("_", 1)
        by_pair.setdefault(frozenset((a, b)), []).append(stem)
    return sorted(sorted(stems)[0] for stems in by_pair.values())


def _stream_smol_single(pair: str) -> Iterator[Group]:
    """Stream one pair's rows as {lang: text}, skipping empty sides."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(SMOL_REPO, f"smolsent/{pair}.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            src, trg = row.get("src"), row.get("trg")
            if src and trg:
                yield {row["sl"]: src, row["tl"]: trg}


def _stream_hf(repo_id: str, config: str | None, split: str = "train") -> hf_datasets.IterableDataset:
    return hf_datasets.load_dataset(repo_id, name=config, split=split, streaming=True)


def _stream_bitext_single(source: str, config: str) -> Iterator[Group]:
    """Stream one opus100 pair as 2-key dicts."""
    if source != "opus100":
        raise ValueError(f"{source!r} is not a config-based bitext source")
    codes = config.split("-", 1)
    for row in _stream_hf(_CONFIG_BASED_BITEXT_REPOS[source], config):
        translation = row.get("translation") or {}
        if all(translation.get(code) for code in codes):
            yield dict(translation)


def default_langs(source: str) -> list[str]:
    """Return the languages that `--langs all` means for a per-language source."""
    if source == "fineweb2":
        return list(_fineweb2.LANGS)
    if source == "fineweb_edu_en":
        return list(_fineweb_edu_en.LANGS)
    if source == "opus100_docs":
        return list(_opus100_docs.LANGS)
    return list(PRETRAINING_LANGS)


def stream_groups(
    source: str,
    langs: list[str] | str | None = None,
    config: str | None = None,
    seed: int = 0,
    is_lang_done: Callable[[str], bool] | None = None,
) -> Iterator[Group | dict[str, bytes]]:
    """Stream any registered source as {lang: text} dicts; `langs`, `config` and `is_lang_done` are source-specific."""
    if source == "synthetic":
        # Callers reject langs="all" for synthetic.
        yield from synthetic.make_synthetic_parallel_groups(
            400, langs=langs or list(synthetic.LANG_PROFILES), seed=seed  # type: ignore[arg-type]
        )
        return
    if source == "oldi_seed":
        yield from oldi_data.load_oldi_seed(langs=langs or "all")
        return
    if source == "flores_dev":
        yield from oldi_data.load_flores_plus(split="dev", langs=langs or "all")
        return
    if source == "smol":
        pairs = list_smol_pairs() if config in (None, "all") else [config]
        if len(pairs) == 1:
            yield from _stream_smol_single(pairs[0])
            return
        yield from streams.interleave(iter(_stream_smol_single(pair)) for pair in pairs)
        return
    if source in ("fineweb2", "wikipedia", "fineweb_edu_en", "opus100_docs"):
        module = PER_LANGUAGE_SOURCES[source]
        lang_list = default_langs(source) if langs in (None, "all") else list(langs)
        if len(lang_list) == 1:
            yield from module.stream_single(lang_list[0])
            return
        yield from streams.interleave_by_language(
            {lang: module.stream_single(lang) for lang in lang_list}, is_lang_done=is_lang_done
        )
        return
    if source in _CONFIG_BASED_BITEXT_REPOS:
        if config in (None, "all"):
            pairs = list_opus100_train_pairs()  # opus100 needs the train-split-filtered lister.
        else:
            pairs = [config]
        if len(pairs) == 1:
            yield from _stream_bitext_single(source, pairs[0])
            return
        yield from streams.interleave(iter(_stream_bitext_single(source, pair)) for pair in pairs)
        return
    raise ValueError(f"unknown source {source!r}; choose from {ALL_SOURCES}")
