"""Resource level per language as recorded in gap_by_language.json."""

import json


def load_levels(path: str) -> dict[str, int]:
    """Return {language: level}, omitting languages without a level."""
    with open(path, encoding="utf-8") as f:
        return {l: v["level"] for l, v in json.load(f)["per_language"].items() if v.get("level") is not None}
