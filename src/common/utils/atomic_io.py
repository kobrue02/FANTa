"""Atomic file writes through a renamed temporary file, without creating parent directories."""

import contextlib
import json
import os
import pickle
from collections.abc import Iterator
from typing import Any


@contextlib.contextmanager
def atomic_path(path: str, tmp_suffix: str | None = None) -> Iterator[str]:
    """Yield a temporary path to write to and rename it to `path` on success."""
    tmp = path + (f".tmp{os.getpid()}" if tmp_suffix is None else tmp_suffix)
    yield tmp
    os.replace(tmp, path)


def write_json(path: str, payload: Any, *, tmp_suffix: str | None = None, encoding: str | None = None, **dump_kwargs: Any) -> None:
    """Atomically `json.dump` the payload into `path`."""
    with atomic_path(path, tmp_suffix) as tmp, open(tmp, "w", encoding=encoding) as f:
        json.dump(payload, f, **dump_kwargs)


def write_pickle(path: str, obj: Any, *, tmp_suffix: str | None = None) -> None:
    """Atomically `pickle.dump` the object into `path`."""
    with atomic_path(path, tmp_suffix) as tmp, open(tmp, "wb") as f:
        pickle.dump(obj, f)
