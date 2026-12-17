"""Pretokenization, merging, encoding and merge checkpoints for SuperBPE."""

import json
import os
import re

from common.utils import bytes_utils
from common.utils import atomic_io

Pair = tuple[int, int]

# pair -> (rank, new symbol id)
MergeInfo = dict[Pair, tuple[int, int]]

# (pair, new_id) in learned order
Merge = tuple[Pair, int]

IdToBytes = dict[int, bytes]

# GPT-2 style pretokenizer whose boundaries Stage 1 respects and Stage 2 removes.
PRETOKEN_RE = re.compile(rb"\s*\S+|\s+")


def pretokenize(raw: str | bytes) -> list[bytes]:
    """Splits str or bytes into pretokens."""
    return PRETOKEN_RE.findall(bytes_utils.to_bytes(raw))


def apply_one_merge(seq: list[int], pair: Pair, new_id: int) -> list[int]:
    """Merges every non-overlapping occurrence of pair in seq, left to right."""
    a, b = pair
    out = []
    i = 0
    n = len(seq)
    while i < n:
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def bpe_encode(seq: list[int], merge_info: MergeInfo) -> list[int]:
    """Applies the lowest-rank merges to seq until none remain."""
    seq = list(seq)
    while True:
        best_rank = None
        best_pair = None
        for a, b in zip(seq, seq[1:]):
            info = merge_info.get((a, b))
            if info is not None and (best_rank is None or info[0] < best_rank):
                best_rank = info[0]
                best_pair = (a, b)
        if best_pair is None:
            return seq
        new_id = merge_info[best_pair][1]
        seq = apply_one_merge(seq, best_pair, new_id)


def load_merge_checkpoint(path: str | None) -> tuple[list[list[int]] | None, list[Merge]]:
    """Returns (sequences, merges) from path, or (None, []) if it does not exist."""
    if not path or not os.path.exists(path):
        return None, []
    with open(path) as f:
        data = json.load(f)
    merges = [(tuple(pair), new_id) for pair, new_id in data["merges"]]
    return data["sequences"], merges


def save_merge_checkpoint(path: str, sequences: list[list[int]], merges: list[Merge]) -> None:
    """Writes the merge checkpoint atomically."""
    atomic_io.write_json(path, {"sequences": sequences, "merges": [[list(pair), new_id] for pair, new_id in merges]}, tmp_suffix=".tmp")
