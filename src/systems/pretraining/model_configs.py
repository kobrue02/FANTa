"""Named model-size presets for --model-size, without vocab_size."""

import dataclasses
from typing import Any


def _swiglu_intermediate_size(hidden_size: int, multiple_of: int = 256) -> int:
    """Return 8/3 of hidden_size, rounded up to `multiple_of` (LLaMA convention)."""
    raw = int(8 * hidden_size / 3)
    return multiple_of * ((raw + multiple_of - 1) // multiple_of)


def _gelu_intermediate_size(hidden_size: int) -> int:
    """Return 4 times hidden_size (GPT-NeoX convention)."""
    return 4 * hidden_size


@dataclasses.dataclass
class ModelConfig:
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_kv_heads: int = 0  # 0 means num_heads (no GQA)
    intermediate_size: int = 2048
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    architecture: str = "llama"
    rotary_pct: float = 1.0  # fraction of head_dim that RoPE applies to
    grad_checkpointing: bool = False
    loss_chunk_size: int = 0  # 0 disables; >0 chunks the lm_head projection

    def num_kv_heads_resolved(self) -> int:
        return self.num_kv_heads or self.num_heads


def _preset(
    hidden_size: int, num_layers: int, num_heads: int, num_kv_heads: int = 0, **overrides: Any
) -> ModelConfig:
    return ModelConfig(
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=_swiglu_intermediate_size(hidden_size),
        **overrides,
    )


def _gpt_neox_preset(hidden_size: int, num_layers: int, num_heads: int, **overrides: Any) -> ModelConfig:
    """Builds a "gpt_neox"-architecture ModelConfig (untied embeddings, rotary_pct 0.25)."""
    return ModelConfig(
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=_gelu_intermediate_size(hidden_size),
        architecture="gpt_neox",
        rotary_pct=0.25,
        tie_embeddings=False,  # no_weight_tying: true in every pythia/*.yml
        **overrides,
    )


# Parameter counts in the comments are the transformer body only.
PRESETS = {
    "tiny": _preset(128, 4, 4),  # ~2-3M body params
    "small": _preset(768, 12, 12),  # ~85M body params
    "medium": _preset(1024, 24, 16),  # ~300M body params
    "large": _preset(1536, 24, 16),  # ~700M body params; grad_checkpointing deliberately off
    "xl": _preset(
        2560, 32, 32, tie_embeddings=False, grad_checkpointing=True
    ),  # ~2.7B body params
    "7b": _preset(
        4096,
        32,
        32,
        num_kv_heads=8,
        max_seq_len=4096,
        tie_embeddings=False,
        grad_checkpointing=True,
    ),  # ~5.9B params total; needs FSDP
    # Pythia suite, checked against EleutherAI/gpt-neox configs.
    "pythia_14m": _gpt_neox_preset(128, 6, 4),
    "pythia_31m": _gpt_neox_preset(256, 6, 8),
    "pythia_70m": _gpt_neox_preset(512, 6, 8),
    "pythia_160m": _gpt_neox_preset(768, 12, 12),
    "pythia_410m": _gpt_neox_preset(1024, 24, 16),
    "pythia_1b": _gpt_neox_preset(2048, 16, 8),
    "pythia_1_4b": _gpt_neox_preset(2048, 24, 16),
    "pythia_2_8b": _gpt_neox_preset(2560, 32, 32, grad_checkpointing=True),
    "pythia_6_9b": _gpt_neox_preset(4096, 32, 32, grad_checkpointing=True),
    "pythia_12b": _gpt_neox_preset(5120, 36, 40, grad_checkpointing=True),
}


def get_preset(name: str) -> ModelConfig:
    """Return a copy of PRESETS[name], raising ValueError if unknown."""
    if name not in PRESETS:
        raise ValueError(f"unknown model size {name!r}; choose from {sorted(PRESETS)}")
    return dataclasses.replace(PRESETS[name])
