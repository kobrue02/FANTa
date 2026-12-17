"""FANTA training data per source (items, languages, sentence pairs) for the training-data table."""

import argparse
import json
import os
from collections import defaultdict

from common.data.spec import loader
from common.data.spec.schema import load_spec

ROLES = ("tokenizer_train_anchor", "tokenizer_train_text")

OUT = "output/results/training_data_by_source.json"


def count_parts(spec, role: str) -> dict[str, dict]:  # type: ignore[no-untyped-def]
    parts: dict[str, dict] = defaultdict(lambda: {"source": None, "items": 0, "languages": set(), "pairs": set(), "pair_items": 0, "sentences": 0})
    for item in loader.iter_role(spec, role, order="by_language"):
        p = parts[item.part]
        p["source"] = item.source
        p["items"] += 1
        p["languages"].update(item.group)
        p["sentences"] += len(item.group)
        if len(item.group) == 2:
            p["pairs"].add(tuple(sorted(item.group)))
            p["pair_items"] += 1
    return {name: {"source": p["source"], "items": p["items"], "languages": len(p["languages"]), "language_pairs": len(p["pairs"]),
                   "pair_items": p["pair_items"], "sentences": p["sentences"]} for name, p in parts.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="Items and languages of the FANTA training data per source.")
    p.add_argument("--spec", default="configs/data/mix_mid.yml")
    args = p.parse_args()
    spec = load_spec(args.spec)
    result = {"spec": args.spec}
    for role in ROLES:
        result[role] = count_parts(spec, role)
        for name, v in result[role].items():
            print(f"{role:<24} {name:<14} items {v['items']:>9,}  languages {v['languages']:>4}  language pairs {v['language_pairs']:>4}  "
                  f"pair items {v['pair_items']:>9,}  sentences {v['sentences']:>9,}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
