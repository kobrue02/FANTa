"""FineWeb-Edu English anchor, keyed "en" like the other mix codes."""

import glob
import os
from collections.abc import Iterator

import datasets as hf_datasets

REPO = "HuggingFaceFW/fineweb-edu"
CONFIG = "default"
LANGS = ["en"]
LOCAL_DIR_ENV = "FINEWEB_EDU_LOCAL_DIR"  # A local copy of the first parquet files, since the Hub stream stalls on long reads.


def _rows() -> Iterator[dict[str, str]]:
    """Return the Hub stream, or local parquet files in the same order so document skip counts stay valid."""
    local = os.environ.get(LOCAL_DIR_ENV)
    if not local:
        return hf_datasets.load_dataset(REPO, name=CONFIG, split="train", streaming=True)
    files = sorted(glob.glob(os.path.join(local, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"{LOCAL_DIR_ENV}={local} holds no parquet files")
    return hf_datasets.load_dataset("parquet", data_files=files, split="train", streaming=True)


def stream_single(lang: str = "en") -> Iterator[dict[str, str]]:
    if lang != "en":
        raise KeyError(f"fineweb_edu_en only provides English, got {lang!r}")
    for row in _rows():
        if row.get("text"):
            yield {"en": row["text"]}
