"""Functional pieces of the decoder: rotary embeddings, chunked cross-entropy and vocabulary padding."""

from typing import Any

import torch
import torch.nn.functional as F


def precompute_rope(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) tables of shape (max_seq_len, head_dim) for rotary embeddings."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.cos(), freqs.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dimension in half and swap the halves with negation (GPT-NeoX-style rotation)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to q and k of shape (B, num_heads, T, head_dim)."""
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


class ChunkedCrossEntropy(torch.autograd.Function):
    """Row-chunked cross-entropy that builds only (chunk_size, vocab_size) logits at a time."""

    @staticmethod
    def forward(
        ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk_size: int, ignore_index: int
    ) -> torch.Tensor:
        num_rows = hidden.shape[0]
        total_loss = hidden.new_zeros(())
        total_count = 0
        for start in range(0, num_rows, chunk_size):
            end = min(start + chunk_size, num_rows)
            chunk_labels = labels[start:end]
            n_valid = int((chunk_labels != ignore_index).sum())
            if n_valid == 0:
                continue
            chunk_logits = hidden[start:end] @ weight.t()
            total_loss = total_loss + F.cross_entropy(
                chunk_logits, chunk_labels, ignore_index=ignore_index, reduction="sum"
            )
            total_count += n_valid
        ctx.save_for_backward(hidden, weight, labels)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.total_count = total_count  # total_count may be 0
        return total_loss / max(total_count, 1)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        hidden, weight, labels = ctx.saved_tensors
        if ctx.total_count == 0:
            return torch.zeros_like(hidden), torch.zeros_like(weight), None, None, None
        chunk_size, ignore_index = ctx.chunk_size, ctx.ignore_index
        scale = grad_output / ctx.total_count
        grad_hidden = torch.zeros_like(hidden)
        grad_weight = torch.zeros_like(weight)
        # Grad mode is off inside backward(), so force it on for the recomputation.
        with torch.enable_grad():
            for start in range(0, hidden.shape[0], chunk_size):
                end = min(start + chunk_size, hidden.shape[0])
                chunk_labels = labels[start:end]
                if not (chunk_labels != ignore_index).any():
                    continue
                chunk_hidden = hidden[start:end].detach().requires_grad_(True)
                chunk_weight = weight.detach().requires_grad_(True)
                chunk_logits = chunk_hidden @ chunk_weight.t()
                chunk_loss = F.cross_entropy(
                    chunk_logits, chunk_labels, ignore_index=ignore_index, reduction="sum"
                )
                g_hidden, g_weight = torch.autograd.grad(chunk_loss * scale, [chunk_hidden, chunk_weight])
                grad_hidden[start:end] = g_hidden
                grad_weight += g_weight
        return grad_hidden, grad_weight, None, None, None


def chunked_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk_size: int, ignore_index: int = -100
) -> torch.Tensor:
    """Compute F.cross_entropy(hidden @ weight.T, labels) chunk by chunk, up to float summation order."""
    return ChunkedCrossEntropy.apply(hidden, weight, labels, chunk_size, ignore_index)


def padded_vocab_size(vocab_size: int, multiple_of: int = 64) -> int:
    """Round vocab_size up to a multiple of `multiple_of`; the extra ids are masked at generation."""
    if vocab_size % multiple_of == 0:
        return vocab_size
    return vocab_size + multiple_of - (vocab_size % multiple_of)
