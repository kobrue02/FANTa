"""Layer-config and chunking helpers for the byte span encoder and decoder."""

import torch

from systems.pretraining import model_configs


def block_config(dim: int, layers: int, heads: int, max_len: int) -> model_configs.ModelConfig:
    """Return a llama-style ModelConfig for a small byte-level stack."""
    return model_configs._preset(dim, layers, heads, max_seq_len=max_len, dropout=0.0, tie_embeddings=False)


def length_chunks(
    lens: torch.Tensor, max_rows: int, max_positions: int
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, int]]]:
    """Group length-sorted spans into calls within max_positions and max_rows, returning (order, [(rows, longest length)])."""
    order = torch.argsort(lens)
    sorted_lens = lens[order].tolist()  # one device sync instead of one per chunk
    chunks, start, n = [], 0, len(sorted_lens)
    while start < n:
        end = start + 1
        while end < n and end - start < max_rows and (end - start + 1) * sorted_lens[end] <= max_positions:
            end += 1
        chunks.append((order[start:end], sorted_lens[end - 1]))
        start = end
    return order, chunks
