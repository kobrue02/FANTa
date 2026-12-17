"""Dataset for shards prepped with --oov-bytes-cap, giving token windows plus OOV span bytes."""

import os

import numpy as np
import torch

from systems.pretraining.oov import side as oov_side
from systems.pretraining.shard_dataset import ShardedTokenDataset


class OovShardedTokenDataset(ShardedTokenDataset):
    """Dataset yielding (x, y, span_bytes, span_lens, oov_idx), where oov_idx maps each of the seq_len+1 window tokens to its span row or -1."""

    def __init__(
        self, shard_dir: str, seq_len: int, num_samples: int, seed: int = 0, index_offset: int = 0,
        shard_files: list[str] | None = None,
    ) -> None:
        super().__init__(shard_dir, seq_len, num_samples, seed, index_offset, shard_files)
        meta = self.meta
        if not meta.get("oov_bytes_cap"):
            raise ValueError(f"{shard_dir} was not prepped with --oov-bytes-cap")
        self.cap = int(meta["oov_bytes_cap"])
        self.oov_id = int(meta["oov_id"])
        names = shard_files if shard_files is not None else meta["shard_files"]
        kept = [n for n in names if os.path.getsize(os.path.join(shard_dir, n)) // self.shards[0].itemsize >= seq_len + 1]
        assert len(kept) == len(self.shards), "shard filtering diverged from open_shards"
        self.sides = [oov_side.OovSide(shard_dir, n, s, self.oov_id) for n, s in zip(kept, self.shards)]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:  # type: ignore[override]
        rng = np.random.default_rng((self.seed, idx + self.index_offset))
        k = int(rng.integers(len(self.shards)))
        start = int(rng.integers(0, len(self.shards[k]) - self.seq_len - 1))
        return self.window_at(k, start)

    def window_at(self, k: int, start: int) -> tuple[torch.Tensor, ...]:
        """Return the item for tokens [start, start+seq_len+1) of shard k."""
        window = self.shards[k][start : start + self.seq_len + 1].astype(np.int64)
        lens, data = self.sides[k].window(start, self.seq_len + 1)
        is_oov = window == self.oov_id
        oov_idx = np.where(is_oov, np.cumsum(is_oov) - 1, -1)
        return (
            torch.from_numpy(window[:-1].copy()), torch.from_numpy(window[1:].copy()),
            torch.from_numpy(oov_side.pad_spans(lens, data, self.cap)), torch.from_numpy(lens.astype(np.int64)),
            torch.from_numpy(oov_idx.astype(np.int64)),
        )


def collate_oov(batch: list[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, ...]:
    """Stack a batch, zero-padding the span tensors to the largest span count."""
    xs, ys, sbs, sls, idxs = zip(*batch)
    k_max = max(max(sb.shape[0] for sb in sbs), 1)
    cap = sbs[0].shape[1]
    span_bytes = torch.zeros(len(batch), k_max, cap, dtype=torch.uint8)
    span_lens = torch.zeros(len(batch), k_max, dtype=torch.int64)
    for i, (sb, sl) in enumerate(zip(sbs, sls)):
        span_bytes[i, : sb.shape[0]] = sb
        span_lens[i, : sl.shape[0]] = sl
    return torch.stack(xs), torch.stack(ys), span_bytes, span_lens, torch.stack(idxs)
