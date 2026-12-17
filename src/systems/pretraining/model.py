"""Decoder-only transformer with two architecture families: "llama" (default) and "gpt_neox" (pythia_* presets)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from systems.pretraining import model_configs
from systems.pretraining.common import ops


class RMSNorm(nn.Module):
    """Root-mean-square layer norm without mean subtraction or bias."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fp32 regardless of ambient autocast dtype.
        dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed.to(dtype)


class LayerNorm(nn.Module):
    """LayerNorm with bias, as used by GPT-NeoX/Pythia."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class Attention(nn.Module):
    """Causal self-attention with RoPE and optional grouped-query attention, using the fused SDPA kernel."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_seq_len: int,
        rope_theta: float,
        dropout: float,
        rotary_pct: float = 1.0,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.dropout = dropout
        # Partial rotary, rounded down to an even dimension.
        self.rotary_dim = int(rotary_pct * self.head_dim)
        self.rotary_dim -= self.rotary_dim % 2

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

        cos, sin = ops.precompute_rope(self.rotary_dim, max_seq_len, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        assert T <= self.rope_cos.shape[0], (
            f"sequence length {T} exceeds this model's max_seq_len "
            f"{self.rope_cos.shape[0]}; RoPE has no precomputed frequencies past that"
        )
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos = self.rope_cos[:T].to(dtype=q.dtype, device=q.device)
        sin = self.rope_sin[:T].to(dtype=q.dtype, device=q.device)
        if self.rotary_dim < self.head_dim:
            q_rot, q_pass = q[..., : self.rotary_dim], q[..., self.rotary_dim :]
            k_rot, k_pass = k[..., : self.rotary_dim], k[..., self.rotary_dim :]
            q_rot, k_rot = ops.apply_rope(q_rot, k_rot, cos, sin)
            q = torch.cat([q_rot, q_pass], dim=-1)
            k = torch.cat([k_rot, k_pass], dim=-1)
        else:
            q, k = ops.apply_rope(q, k, cos, sin)

        if self.num_kv_heads != self.num_heads:
            # GQA: repeat each kv head for its query group.
            group_size = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(group_size, dim=1)
            v = v.repeat_interleave(group_size, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """LLaMA's gated MLP: down(silu(gate(x)) * up(x))."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GELUMLP(nn.Module):
    """GPT-NeoX/Pythia's plain (non-gated) MLP: down(gelu(up(x)))."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.dense_h_to_4h = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.dense_4h_to_h = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(x)))


class TransformerBlock(nn.Module):
    """One block: sequential residual for "llama", parallel residual for "gpt_neox" (set by cfg.architecture)."""

    def __init__(self, cfg: model_configs.ModelConfig) -> None:
        super().__init__()
        self.parallel_residual = cfg.architecture == "gpt_neox"
        norm_cls = LayerNorm if self.parallel_residual else RMSNorm
        self.norm1 = norm_cls(cfg.hidden_size, cfg.norm_eps)
        self.attn = Attention(
            cfg.hidden_size,
            cfg.num_heads,
            cfg.num_kv_heads_resolved(),
            cfg.max_seq_len,
            cfg.rope_theta,
            cfg.dropout,
            rotary_pct=cfg.rotary_pct,
        )
        if self.parallel_residual:
            self.mlp = GELUMLP(cfg.hidden_size, cfg.intermediate_size)
        else:
            self.norm2 = norm_cls(cfg.hidden_size, cfg.norm_eps)
            self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.parallel_residual:
            normed = self.norm1(x)
            x = x + self.dropout(self.attn(normed)) + self.dropout(self.mlp(normed))
            return x
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class TransformerLM(nn.Module):
    """Decoder-only language model whose vocab_size comes from the tokenizer, not from `cfg`."""

    def __init__(self, cfg: model_configs.ModelConfig, vocab_size: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size  # unpadded size
        padded_vocab_size = ops.padded_vocab_size(vocab_size)
        self.embed = nn.Embedding(padded_vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.num_layers))
        norm_cls = LayerNorm if cfg.architecture == "gpt_neox" else RMSNorm
        self.norm = norm_cls(cfg.hidden_size, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, padded_vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        if cfg.architecture == "gpt_neox":
            self._init_weights_gpt_neox()
        else:
            self.apply(self._init_weights)
            residual_scale = 1.0 / math.sqrt(2 * cfg.num_layers)
            for name, p in self.named_parameters():
                if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                    with torch.no_grad():
                        p.mul_(residual_scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_weights_gpt_neox(self) -> None:
        """Apply GPT-NeoX's init: wang_init for output projections, small_init elsewhere."""
        small_std = math.sqrt(2 / (5 * self.cfg.hidden_size))
        wang_std = 2 / (self.cfg.num_layers * math.sqrt(self.cfg.hidden_size))
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = wang_std if name.endswith("o_proj") or name.endswith("dense_4h_to_h") else small_std
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=small_std)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embed.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return (logits, loss) with unshifted labels; logits is None when the loss is chunked."""
        x = self.embed(input_ids)
        for block in self.blocks:
            if self.cfg.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.norm(x)

        if labels is not None and self.cfg.loss_chunk_size > 0:
            loss = ops.chunked_cross_entropy(
                x.reshape(-1, x.size(-1)),
                self.lm_head.weight,
                labels.reshape(-1),
                self.cfg.loss_chunk_size,
            )
            return None, loss

        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self, input_ids: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None
    ) -> torch.Tensor:
        """Sample continuation ids for a (1, T) input without a KV cache, for qualitative checks only."""
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.cfg.max_seq_len :]
            # Not self.forward(): FSDP2's unshard hook only fires through __call__.
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            if next_logits.size(-1) > self.vocab_size:
                # Mask padding slots so sampling cannot return an invalid id.
                next_logits[:, self.vocab_size :] = float("-inf")
            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids
