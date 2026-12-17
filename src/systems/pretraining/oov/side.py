"""Per-shard side files holding the raw bytes of out-of-vocabulary (OOV) spans."""

import os

import numpy as np
import numpy.typing as npt

BLOCK = 4096  # tokens per index block
SUFFIXES = (".oovlen.bin", ".oovbytes.bin", ".oovblk.bin")


def side_names(shard_name: str) -> list[str]:
    """Return the three side filenames of a shard."""
    stem = shard_name[: -len(".bin")] if shard_name.endswith(".bin") else shard_name
    return [stem + s for s in SUFFIXES]


def block_index(ids: npt.NDArray[np.integer], lens: npt.NDArray[np.uint8], oov_id: int) -> npt.NDArray[np.uint64]:
    """Return, per block of tokens, the number of OOV tokens and OOV bytes before it."""
    cum_tokens = np.concatenate([[0], np.cumsum(ids == oov_id)])
    cum_bytes = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    starts = np.arange(0, max(len(ids), 1), BLOCK)
    oov_before = cum_tokens[starts]
    return np.stack([oov_before, cum_bytes[oov_before]], axis=1).astype(np.uint64)


def write_side_files(
    output_dir: str, shard_name: str, ids: npt.NDArray[np.integer], lens: npt.NDArray[np.uint8],
    data: bytes, oov_id: int,
) -> None:
    """Write one shard's side files, raising ValueError on inconsistent counts."""
    n_oov = int((ids == oov_id).sum())
    if n_oov != len(lens) or int(lens.sum(dtype=np.int64)) != len(data):
        raise ValueError(
            f"{shard_name}: {n_oov} OOV ids but {len(lens)} lens summing to "
            f"{int(lens.sum(dtype=np.int64))} bytes vs {len(data)} data bytes; side data out of step"
        )
    len_name, bytes_name, blk_name = side_names(shard_name)
    lens.astype(np.uint8).tofile(os.path.join(output_dir, len_name))
    with open(os.path.join(output_dir, bytes_name), "wb") as f:
        f.write(data)
    block_index(ids, lens, oov_id).tofile(os.path.join(output_dir, blk_name))


class OovSide:
    """Memory-mapped reader for one shard's side files."""

    def __init__(self, shard_dir: str, shard_name: str, ids: npt.NDArray[np.integer], oov_id: int) -> None:
        len_name, bytes_name, blk_name = (os.path.join(shard_dir, n) for n in side_names(shard_name))
        self.ids, self.oov_id = ids, oov_id
        self.lens = np.memmap(len_name, dtype=np.uint8, mode="r") if os.path.getsize(len_name) else np.empty(0, np.uint8)
        self.data = np.memmap(bytes_name, dtype=np.uint8, mode="r") if os.path.getsize(bytes_name) else np.empty(0, np.uint8)
        self.blk = np.fromfile(blk_name, dtype=np.uint64).reshape(-1, 2)

    def window(self, start: int, length: int) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """Return the lengths and concatenated bytes of the OOV spans in tokens [start, start+length)."""
        b = start // BLOCK
        first_oov, first_byte = int(self.blk[b, 0]), int(self.blk[b, 1])
        pre = int((self.ids[b * BLOCK : start] == self.oov_id).sum())
        if pre:
            first_byte += int(self.lens[first_oov : first_oov + pre].sum(dtype=np.int64))
            first_oov += pre
        n_win = int((self.ids[start : start + length] == self.oov_id).sum())
        lens = np.asarray(self.lens[first_oov : first_oov + n_win])
        return lens, np.asarray(self.data[first_byte : first_byte + int(lens.sum(dtype=np.int64))])


def pad_spans(lens: npt.NDArray[np.uint8], data: npt.NDArray[np.uint8], cap: int) -> npt.NDArray[np.uint8]:
    """Zero-pad spans to (n_spans, cap); mask by `lens`, since a real byte can be 0."""
    out = np.zeros((len(lens), cap), dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    for i, n in enumerate(lens):
        out[i, :n] = data[offsets[i] : offsets[i] + n]
    return out
