"""Hashes and provenance records shared by the vocabulary and BPE builders."""

import hashlib
import os
from typing import Any

from common.utils import atomic_io


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                return h.hexdigest()
            h.update(block)


def file_identity(path: str | None) -> dict[str, Any] | None:
    """Returns path, sha256 and size of a file, or None without a path."""
    if not path:
        return None
    if not os.path.isfile(path):
        return {"path": path, "sha256": None, "missing": True}
    return {"path": path, "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


def spec_identity(path: str | None) -> dict[str, Any] | None:
    """Returns path, name and hash of a data spec."""
    if not path:
        return None
    from common.data.spec.schema import load_spec, spec_hash

    spec = load_spec(path)
    return {"path": path, "name": spec.name, "hash": spec_hash(spec)}


def write_json(path: str, body: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    atomic_io.write_json(path, body, encoding="utf-8", indent=1, ensure_ascii=False, default=str)
