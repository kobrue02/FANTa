"""Evaluation-only loaders (never training data): Indigenous panel, Tatoeba-MT and BibleNLP."""

import itertools
import json
import os
from collections.abc import Iterable, Iterator

from huggingface_hub import HfApi
from common.data.sources.streams import Group
from common.data.sources import streams


TATOEBA_MT_REPO = "Helsinki-NLP/tatoeba_mt"
BIBLE_NLP_REPO = "bible-nlp/biblenlp-corpus"
BIBLE_NLP_LOCAL_DIR = "data/bible_nlp"  # Needs a one-time prepare_bible_nlp run (no live fallback).
INDIGENOUS_PANEL_LOCAL_DIR = "data/indigenous_panel"  # Needs a one-time indigenous.prepare run.


def list_tatoeba_mt_pairs(split: str = "test") -> list[str]:
    """Return the live dev or test pairs in the dataset's own naming."""
    if split not in ("dev", "test"):
        raise ValueError(f"tatoeba_mt has no {split!r} split; choose 'dev' or 'test'")
    prefix, suffix = f"{split}/tatoeba-{split}.", ".tsv"
    files = HfApi().list_repo_files(TATOEBA_MT_REPO, repo_type="dataset")
    return sorted(f[len(prefix) : -len(suffix)] for f in files if f.startswith(prefix) and f.endswith(suffix))


def _parse_tatoeba_mt_config(config: str | None) -> tuple[str, str]:
    """Parse a "{split}/{pair-or-all}" config, defaulting to the test split."""
    if config is None or config == "all":
        return "test", "all"
    if "/" not in config:
        raise ValueError(f"tatoeba_mt config must be '{{split}}/{{pair-or-all}}' or 'all', got {config!r}")
    split, pair = config.split("/", 1)
    if split not in ("dev", "test"):
        raise ValueError(f"tatoeba_mt has no {split!r} split; choose 'dev' or 'test'")
    return split, pair


def _stream_tatoeba_mt_single(split: str, pair: str) -> Iterator[Group]:
    """Stream one pair's TSV rows, trusting each row's language codes."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(TATOEBA_MT_REPO, f"{split}/tatoeba-{split}.{pair}.tsv", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                continue
            src_lang, tgt_lang, src_text, tgt_text = parts
            if src_text and tgt_text:
                yield {src_lang: src_text, tgt_lang: tgt_text}


def _load_bible_nlp_local(output_dir: str, langs: list[str]) -> list[Group]:
    """Return one group per verse id shared by all `langs` in the local files."""
    if not os.path.isdir(output_dir):
        raise ValueError(
            f"bible_nlp needs a one-time local prep step before it can be used; {output_dir!r} "
            f"doesn't exist. Run: python -m common.data.sources.prepare_bible_nlp --output-dir {output_dir}"
        )
    per_lang: dict[str, dict[str, str]] = {}
    for lang in langs:
        path = os.path.join(output_dir, f"{lang}.jsonl")
        if not os.path.exists(path):
            raise ValueError(
                f"bible_nlp has no prepared data for language {lang!r} (looked for {path!r}); see "
                f"{os.path.join(output_dir, 'metadata.json')!r} for every language actually prepared"
            )
        with open(path, encoding="utf-8") as f:
            per_lang[lang] = {}
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                per_lang[lang][row["id"]] = row["text"]
    common_ids = sorted(set.intersection(*(set(d) for d in per_lang.values())))
    return [{lang: per_lang[lang][i] for lang in langs} for i in common_ids]


def stream_bible_nlp(langs: Iterable[str], output_dir: str | None = None) -> Iterator[Group]:
    """Yield parallel groups from the local Bible NLP files."""
    langs = list(langs)
    if not langs:
        raise ValueError("bible_nlp requires at least one language")
    yield from _load_bible_nlp_local(output_dir or BIBLE_NLP_LOCAL_DIR, langs)


def list_indigenous_panel_pairs(output_dir: str | None = None) -> list[str]:
    """Return the pair codes with locally prepared data."""
    output_dir = output_dir or INDIGENOUS_PANEL_LOCAL_DIR
    if not os.path.isdir(output_dir):
        return []
    return sorted(fname[: -len(".jsonl")] for fname in os.listdir(output_dir) if fname.endswith(".jsonl"))


def _stream_indigenous_panel_single(pair: str, output_dir: str | None = None) -> Iterator[Group]:
    """Stream one pair's prepared JSONL rows."""
    output_dir = output_dir or INDIGENOUS_PANEL_LOCAL_DIR
    path = os.path.join(output_dir, f"{pair}.jsonl")
    if not os.path.exists(path):
        raise ValueError(
            f"indigenous_panel needs a one-time local prep step before it can be used; {path!r} "
            f"doesn't exist. Run: python -m common.data.indigenous.prepare --output-dir {output_dir}"
        )
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def stream_indigenous_panel(config: str | None = None, max_samples_per_pair: int | None = None) -> Iterator[Group]:
    """Stream one panel pair, or all of them interleaved."""
    pairs = list_indigenous_panel_pairs() if config in (None, "all") else [config]

    def _pair_stream(pair: str) -> Iterator[Group]:
        it = _stream_indigenous_panel_single(pair)
        return itertools.islice(it, max_samples_per_pair) if max_samples_per_pair else it

    if len(pairs) == 1:
        yield from _pair_stream(pairs[0])
        return
    yield from streams.interleave(iter(_pair_stream(pair)) for pair in pairs)
