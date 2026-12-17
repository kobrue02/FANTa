"""Memory-mapped reader for packed token shards written by data_prep.py."""

import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset

# written by data_prep.py
ShardMeta = dict[str, Any]


def load_shard_meta(shard_dir: str) -> ShardMeta:
    with open(os.path.join(shard_dir, "shards_meta.json"), "r") as f:
        return json.load(f)


def open_shards(
    shard_dir: str, meta: ShardMeta, min_len: int, shard_files: list[str] | None = None
) -> list[npt.NDArray[np.integer]]:
    """Open shards as read-only memmaps, dropping any shorter than `min_len` tokens."""
    dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
    names = shard_files if shard_files is not None else meta["shard_files"]
    shards = [np.memmap(os.path.join(shard_dir, name), dtype=dtype, mode="r") for name in names]
    return [s for s in shards if len(s) >= min_len]


class ShardedTokenDataset(Dataset):
    """Serve random windows seeded only from (seed, idx), so resuming is deterministic."""

    def __init__(
        self,
        shard_dir: str,
        seq_len: int,
        num_samples: int,
        seed: int = 0,
        index_offset: int = 0,
        shard_files: list[str] | None = None,
    ) -> None:
        """Open the shards of `shard_dir`.

        Args:
            index_offset: resumes the same sample sequence after --resume-from.
            shard_files: subset of shard filenames; None uses every shard.
        """
        self.meta = load_shard_meta(shard_dir)
        self.seq_len = seq_len
        self.num_samples = num_samples
        self.seed = seed
        self.index_offset = index_offset
        self.shards = open_shards(shard_dir, self.meta, seq_len + 1, shard_files)
        if not self.shards:
            raise ValueError(
                f"no shard in {shard_dir} has more than seq_len={seq_len} tokens"
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng((self.seed, idx + self.index_offset))
        shard = self.shards[rng.integers(len(self.shards))]
        start = int(rng.integers(0, len(shard) - self.seq_len - 1))
        window = shard[start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(window[:-1].copy())
        y = torch.from_numpy(window[1:].copy())
        return x, y
