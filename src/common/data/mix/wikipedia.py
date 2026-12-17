"""Wikipedia (20231101) reader keyed by FineWeb-2-style codes."""
# Only `als` is overridden: FineWeb-2 uses it for Tosk Albanian (`sq` wiki), while the `als` wiki is Alemannic.

from collections.abc import Iterator

import datasets as hf_datasets

REPO = "wikimedia/wikipedia"
SNAPSHOT = "20231101"
WIKI_CODE_OVERRIDES = {"als": "sq"}


def config_for(lang: str) -> str:
    return f"{SNAPSHOT}.{WIKI_CODE_OVERRIDES.get(lang, lang)}"


def stream_single(lang: str) -> Iterator[dict[str, str]]:
    for row in hf_datasets.load_dataset(REPO, name=config_for(lang), split="train", streaming=True):
        if row.get("text"):
            yield {lang: row["text"]}
