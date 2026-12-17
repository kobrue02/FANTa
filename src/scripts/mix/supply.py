"""Estimate per-language text supply of the mix sources from Hub parquet sizes (about 30% accurate) into supply.json."""

import argparse
import json
import os
import sys

from huggingface_hub import HfApi

from common.data.sources import corpora
from common.data.mix import fineweb2

OUT = os.path.join(os.path.dirname(__file__), "supply.json")
WIKI_FACTOR, OPUS_FACTOR = 2.8, 2.5


def _train_bytes(api: HfApi, repo: str, path: str, name_has_train: bool = True) -> int:
    try:
        return sum(f.size for f in api.list_repo_tree(repo, repo_type="dataset", path_in_repo=path, recursive=False)
                   if getattr(f, "size", None) and (not name_has_train or "train" in f.path.split("/")[-1]))
    except Exception as e:  # a language without that config has no supply there
        print(f"  {repo}/{path}: {type(e).__name__}", file=sys.stderr)
        return 0


def fetch(api: HfApi | None = None) -> dict[str, dict[str, int]]:
    api = api or HfApi()
    out: dict[str, dict[str, int]] = {"fineweb2": {}, "wikipedia": {}, "opus100": {}}
    for code, config in fineweb2.CODE_TO_CONFIG.items():
        factor = 2.4 if config.endswith("_Latn") else 3.0
        out["fineweb2"][code] = int(_train_bytes(api, fineweb2.REPO, f"data/{config}/train", name_has_train=False) * factor)
    wiki_codes = {"als": "sq"}
    for code in corpora.PRETRAINING_LANGS:
        out["wikipedia"][code] = int(_train_bytes(api, "wikimedia/wikipedia", f"20231101.{wiki_codes.get(code, code)}") * WIKI_FACTOR)
    pairs = [t.path for t in api.list_repo_tree("Helsinki-NLP/opus-100", repo_type="dataset", recursive=False)]
    for pair in pairs:
        if pair.count("-") != 1:  # README.md, .gitattributes, ...
            continue
        a, b = pair.split("-")
        if "en" not in (a, b):
            continue
        other = b if a == "en" else a
        if other in corpora.PRETRAINING_LANGS:
            out["opus100"][other] = int(_train_bytes(api, "Helsinki-NLP/opus-100", pair) * OPUS_FACTOR)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the per-language text supply of the mix's sources.")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    supply = fetch()
    with open(args.out, "w") as f:
        json.dump(supply, f, indent=1, sort_keys=True)
    for src, d in supply.items():
        print(f"{src}: {len(d)} languages, {sum(d.values()) / 1e9:,.1f} GB estimated text")


if __name__ == "__main__":
    main()
