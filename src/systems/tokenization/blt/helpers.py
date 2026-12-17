"""Rotary-embedding helpers of the BLT entropy model."""

import torch


def precompute_freqs_cis(head_dim: int, max_seqlen: int, theta: float) -> torch.Tensor:
    """Returns the RoPE table as real 2x2 rotation matrices (complex64 is poorly supported on CPU/MPS)."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim))
    t = torch.arange(max_seqlen)
    freqs = torch.outer(t, freqs).float()
    cos, sin = freqs.cos(), freqs.sin()
    return torch.stack((cos, -sin, sin, cos), dim=-1).view(*freqs.size(), 2, 2)


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies rotary embeddings.

    Args:
        xq, xk: (B, T, n_heads, head_dim).
        freqs_cis: (T, head_dim/2, 2, 2).
    """
    xq_ = xq.reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.reshape(*xk.shape[:-1], -1, 1, 2)
    fc = freqs_cis.view(1, xq_.shape[1], 1, -1, 2, 2)
    xq_out = (xq_ * fc).sum(-1).flatten(3)
    xk_out = (xk_ * fc).sum(-1).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
