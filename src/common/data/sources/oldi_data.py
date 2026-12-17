"""Loaders for OLDI seed, FLORES+ and BOUQuET dev/test."""

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from huggingface_hub import hf_hub_download, list_repo_files
from tqdm.auto import tqdm
from common.data.sources.streams import Group

# One parallel group, lang -> text.

LANG_SCRIPT = {
    "arz": "arz_Arab",
    "bam": "bam_Latn",
    "ben": "ben_Beng",
    "eng": "eng_Latn",
    "kas": "kas_Arab",
    "lij": "lij_Latn",
    "mni": "mni_Beng",
    "nqo": "nqo_Nkoo",
    "spa": "spa_Latn",
}


def _download(repo_id: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")


def _load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _list_all_stems(repo_id: str, dir_prefix: str, ext: str = ".jsonl") -> list[str]:
    """Return all language stems under `dir_prefix` from the live file listing."""
    prefix = dir_prefix + "/"
    files = list_repo_files(repo_id, repo_type="dataset")
    return sorted(
        f[len(prefix) : -len(ext)]
        for f in files
        if f.startswith(prefix) and f.endswith(ext)
    )


def _map_langs(fn: Any, items: list, workers: int) -> list:
    """Map fn over items in order, in a thread pool when workers > 1."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def _load_ngram_parallel(repo_id: str, dir_prefix: str, langs: str | list[str], workers: int = 1) -> list[Group]:
    """Load per-language files joined by id, keyed by full lang_Script stem when langs="all"."""
    if langs == "all":
        stems = _list_all_stems(repo_id, dir_prefix)
        lang_to_stem = dict(zip(stems, stems))
    else:
        lang_to_stem = {lang: LANG_SCRIPT[lang] for lang in langs}

    def fetch(item: tuple[str, str]) -> dict:
        path = _download(repo_id, f"{dir_prefix}/{item[1]}.jsonl")
        return {r["id"]: r["text"] for r in _load_jsonl(path)}

    entries = list(tqdm(lang_to_stem.items(), desc=f"loading {repo_id}/{dir_prefix}", unit="lang"))
    per_lang = dict(zip(lang_to_stem, _map_langs(fetch, entries, workers)))
    common_ids = sorted(set.intersection(*(set(d) for d in per_lang.values())))
    return [{lang: per_lang[lang][i] for lang in lang_to_stem} for i in common_ids]


def load_oldi_seed(langs: str | list[str] = "all", workers: int = 1) -> list[Group]:
    return _load_ngram_parallel("openlanguagedata/oldi_seed", "seed", langs, workers)


def load_flores_plus(split: str = "dev", langs: str | list[str] = "all", workers: int = 1) -> list[Group]:
    return _load_ngram_parallel("openlanguagedata/flores_plus", split, langs, workers)


def _load_bouquet_split(split: str, langs: str | list[str], workers: int = 1) -> list[Group]:
    """Load a BOUQuET split joined by uniq_id as a union, since an intersection silently drops rows."""
    import pyarrow.parquet as pq

    if langs == "all":
        stems = _list_all_stems(
            "facebook/bouquet", f"data/paragraph_level/{split}", ext=".parquet"
        )
        lang_to_stem = dict(zip(stems, stems))
    else:
        lang_to_stem = {lang: LANG_SCRIPT[lang] for lang in langs}

    def fetch(item: tuple[str, str]) -> dict:
        rows = []
        for level in ("paragraph_level", "sentence_level"):
            path = _download("facebook/bouquet", f"data/{level}/{split}/{item[1]}.parquet")
            rows.extend(pq.read_table(path).to_pylist())
        return {r["uniq_id"]: r["src_text"] for r in rows}

    entries = list(tqdm(lang_to_stem.items(), desc=f"loading facebook/bouquet/{split}", unit="lang"))
    per_lang = dict(zip(lang_to_stem, _map_langs(fetch, entries, workers)))

    all_ids: set[Any] = set()  # uniq_id's type varies by source.
    for id_to_text in per_lang.values():
        all_ids.update(id_to_text)
    return [
        {lang: per_lang[lang][i] for lang in lang_to_stem if i in per_lang[lang]}
        for i in sorted(all_ids)
    ]


def load_bouquet_dev(langs: str | list[str] = "all", workers: int = 1) -> list[Group]:
    return _load_bouquet_split("dev", langs, workers)


def load_bouquet_test(langs: str | list[str] = "all", workers: int = 1) -> list[Group]:
    """Load the held-out BOUQuET test split, reserved for final reported numbers."""
    return _load_bouquet_split("test", langs, workers)
