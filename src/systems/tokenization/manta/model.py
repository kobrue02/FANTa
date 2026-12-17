"""MANTa neural tokenizer (Godey et al. 2022), scaled down from the paper."""

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from systems.tokenization.manta import helpers

# floor on the Gaussian's variance
_MIN_VARIANCE = 1e-3


class SlidingWindowAttention(nn.Module):
    """Self-attention where position i only attends to |i - j| <= window, done by masking the full score matrix."""

    def __init__(self, dim: int, num_heads: int, window: int) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window = window
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attends over x.

        Args:
            x: (B, T, D).
            key_padding_mask: (B, T), True where padded.
        """
        B, T, D = x.shape
        qkv = (
            self.qkv(x)
            .view(B, T, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, num_heads, T, head_dim)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )  # (B, H, T, T)

        idx = torch.arange(T, device=x.device)
        outside_band = (
            idx.unsqueeze(0) - idx.unsqueeze(1)
        ).abs() > self.window
        disallow = outside_band.unsqueeze(0).unsqueeze(
            0
        )
        if key_padding_mask is not None:
            disallow = disallow | key_padding_mask.view(B, 1, 1, T)
        scores = scores.masked_fill(disallow, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        # A fully padded window gives a NaN softmax; zero it before backward().
        attn = torch.nan_to_num(attn)

        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(B, T, D)
        return self.out_proj(out)


class FrontierLayer(nn.Module):
    """Pre-norm transformer block with sliding-window attention."""

    def __init__(self, dim: int, num_heads: int, window: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SlidingWindowAttention(dim, num_heads, window)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Linear(dim * ffn_mult, dim)
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class FrontierPredictor(nn.Module):
    """Stack of FrontierLayers giving one boundary logit per byte."""

    def __init__(self, dim: int, num_heads: int, window: int, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [FrontierLayer(dim, num_heads, window) for _ in range(num_layers)]
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return self.head(x).squeeze(-1)  # (B, T) logits


@dataclasses.dataclass
class MantaOutput:
    """Outputs of one forward pass."""

    logits: torch.Tensor  # (B, T, 256) next-byte logits
    assignment: torch.Tensor  # (B, T, num_blocks), soft P(byte i in block b)
    frontier_prob: torch.Tensor  # (B, T) boundary probability p_i
    mu: torch.Tensor  # (B, T) mean block index (Eq. 1)
    sigma: torch.Tensor  # (B, T) std of block index (Eq. 1)


class MantaModel(nn.Module):
    """MANTa: soft byte-to-block assignment, pooling, a block-level GRU and next-byte prediction."""

    def __init__(
        self,
        dim: int = 64,
        window: int = 8,
        num_frontier_layers: int = 2,
        num_frontier_heads: int = 4,
        block_hidden_size: int = 64,
        num_block_layers: int = 1,
        max_extra_sigma: float = 3.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        # std devs past the last mean block index kept as candidate blocks
        self.max_extra_sigma = max_extra_sigma

        self.byte_embed = nn.Embedding(256, dim)
        self.frontier = FrontierPredictor(
            dim, num_frontier_heads, window, num_frontier_layers
        )
        # Bidirectional, like the paper's non-causal block layers.
        self.block_rnn = nn.GRU(
            dim,
            block_hidden_size,
            num_layers=num_block_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.block_proj = nn.Linear(block_hidden_size * 2, dim)
        self.output_head = nn.Linear(dim, 256)

    def forward(self, byte_ids: torch.Tensor, lengths: torch.Tensor) -> MantaOutput:
        """Runs the model on right-padded byte_ids (B, T) with real lengths."""
        B, T = byte_ids.shape
        device = byte_ids.device
        byte_emb = self.byte_embed(
            byte_ids
        )  # (B, T, dim)

        position_idx = torch.arange(T, device=device)
        padding_mask = position_idx.unsqueeze(0) >= lengths.unsqueeze(
            1
        )  # (B, T), True = pad

        # Positions go only to the frontier predictor; pooling uses position-free embeddings.
        frontier_input = byte_emb + helpers.sinusoidal_positional_encoding(
            T, self.dim, device
        ).unsqueeze(0)
        frontier_logit = self.frontier(frontier_input, padding_mask)
        p = torch.sigmoid(frontier_logit)
        p = p.masked_fill(padding_mask, 0.0)

        # Eq. 1: mu and sigma are the mean and std of a sum of Bernoulli(p_k).
        mu = torch.cumsum(p, dim=1)
        variance = torch.cumsum(p * (1 - p), dim=1).clamp_min(_MIN_VARIANCE)
        sigma = torch.sqrt(variance)

        # Each sequence's last (mu, sigma) bounds the block range; num_blocks is the batch maximum.
        last_idx = (lengths - 1).clamp_min(0)
        mu_L = mu.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        sigma_L = sigma.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        num_blocks_per_seq = (
            torch.ceil(mu_L + self.max_extra_sigma * sigma_L).long() + 1
        )
        num_blocks = int(num_blocks_per_seq.max().clamp_min(1).item())

        block_idx = (
            torch.arange(num_blocks, device=device).view(1, 1, num_blocks).float()
        )
        mu_exp = mu.unsqueeze(-1)
        sigma_exp = sigma.unsqueeze(-1)
        # The 2*sigma^2 denominator deliberately differs from the reference checkpoint.
        log_density = -((block_idx - mu_exp) ** 2) / (2 * sigma_exp**2)
        assignment = torch.softmax(
            log_density, dim=-1
        )
        # softmax does not zero the padding rows.
        assignment = assignment.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        weighted_sum = torch.bmm(
            assignment.transpose(1, 2), byte_emb
        )
        block_weight = assignment.sum(dim=1, keepdim=True).transpose(
            1, 2
        )
        # Epsilon avoids 0/0 for unused trailing blocks.
        pooled = weighted_sum / (block_weight + 1e-8)

        block_hidden, _ = self.block_rnn(pooled)
        block_hidden = self.block_proj(block_hidden)

        byte_hidden = torch.bmm(assignment, block_hidden)

        logits = self.output_head(byte_hidden)
        return MantaOutput(
            logits=logits, assignment=assignment, frontier_prob=p, mu=mu, sigma=sigma
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def next_byte_loss(
    byte_ids: torch.Tensor, lengths: torch.Tensor, logits: torch.Tensor
) -> tuple[torch.Tensor, int, int]:
    """Next-byte cross-entropy, returned as (loss, num_valid_positions, num_correct)."""
    B, T = byte_ids.shape
    device = byte_ids.device
    targets = torch.zeros_like(byte_ids)
    targets[:, :-1] = byte_ids[:, 1:]

    position_idx = torch.arange(T, device=device)
    valid_mask = position_idx.unsqueeze(0) < (lengths - 1).unsqueeze(1)

    per_position_loss = F.cross_entropy(
        logits.transpose(1, 2), targets, reduction="none"
    )
    num_valid = valid_mask.sum().clamp_min(1)
    loss = (per_position_loss * valid_mask).sum() / num_valid

    predictions = logits.argmax(dim=-1)
    num_correct = ((predictions == targets) & valid_mask).sum()
    return loss, int(num_valid.item()), int(num_correct.item())
