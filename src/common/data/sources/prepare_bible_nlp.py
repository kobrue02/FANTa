"""One-time local conversion of the ~5.2GB biblenlp-corpus into per-language JSONL files."""

import argparse
import json
import os
from typing import Any

import ijson
import requests
from huggingface_hub import hf_hub_url
from tqdm.auto import tqdm

from common.data.sources import eval_sources


def _verse_key_to_id(verses: list[str]) -> str:
    return ";;".join(verses)


def prepare_bible_nlp(output_dir: str, limit: int | None = None, request_timeout: int = 1800) -> dict[str, dict]:
    """Stream corpus.json once into one JSONL per language plus metadata.json, and return the metadata."""
    os.makedirs(output_dir, exist_ok=True)
    url = hf_hub_url(eval_sources.BIBLE_NLP_REPO, "corpus.json", repo_type="dataset")
    resp = requests.get(url, stream=True, timeout=request_timeout)
    resp.raise_for_status()

    metadata = {}
    try:
        for lang, entries in tqdm(ijson.kvitems(resp.raw, ""), desc="bible_nlp languages", unit="lang"):
            by_file: dict[str, list[dict[str, Any]]] = {}  # ijson entries are untyped.
            for entry in entries:
                by_file.setdefault(entry["file"], []).append(entry)
            best_file = max(by_file, key=lambda f: len(by_file[f]))
            chosen = by_file[best_file]

            rows = [
                {"id": _verse_key_to_id(entry["verses"]), "text": entry["text"]}
                for entry in chosen
                if entry.get("text")
            ]
            if not rows:
                continue

            with open(os.path.join(output_dir, f"{lang}.jsonl"), "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            metadata[lang] = {
                "file": best_file,
                "num_verses": len(rows),
                "license": chosen[0].get("license", ""),
                "copyright": chosen[0].get("copyright", ""),
                "num_alternative_translations": len(by_file) - 1,
                "alternative_files": sorted(f for f in by_file if f != best_file),
            }
            if limit and len(metadata) >= limit:
                break
    finally:
        resp.close()

    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"wrote {len(metadata)} languages to {output_dir!r} (see metadata.json for per-language detail)")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-time download+convert of bible-nlp/biblenlp-corpus into this project's own local JSONL schema."
    )
    parser.add_argument("--output-dir", type=str, default="data/bible_nlp")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    prepare_bible_nlp(args.output_dir)


if __name__ == "__main__":
    main()
