"""FANTA model: MantaModel plus fairness and rate-anchor losses."""

from collections import defaultdict

import torch

from systems.tokenization.manta.model import MantaModel, next_byte_loss  # noqa: F401
from systems.tokenization.manta.model import MantaOutput


def differentiable_gini(values: torch.Tensor) -> torch.Tensor:
    """Differentiable Gini coefficient of a 1-D tensor (zero if undefined)."""
    n = values.numel()
    if n <= 1:
        return values.sum() * 0.0
    sorted_vals, _ = torch.sort(values)
    total = sorted_vals.sum()
    if total.item() <= 0:
        return values.sum() * 0.0
    index = torch.arange(1, n + 1, dtype=values.dtype, device=values.device)
    return (2 * (index * sorted_vals).sum() - (n + 1) * total) / (n * total)


def per_lang_compression_rate(
    langs: list[str], lengths: torch.Tensor, output: MantaOutput, eps: float = 1e-6
) -> dict[str, torch.Tensor]:
    """Differentiable mean compression rate per language."""
    B = lengths.shape[0]
    last_idx = (lengths - 1).clamp_min(0)
    expected_blocks = (
        output.mu.gather(1, last_idx.unsqueeze(1)).squeeze(1) + 1
    )  # (B,), not detached
    rates = lengths.to(expected_blocks.dtype) / (expected_blocks + eps)

    rates_by_lang = defaultdict(list)
    for i in range(B):
        rates_by_lang[langs[i]].append(rates[i])
    return {lang: torch.stack(vals).mean() for lang, vals in rates_by_lang.items()}


def fairness_loss(
    langs: list[str], lengths: torch.Tensor, output: MantaOutput
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Gini penalty on the per-language compression rates."""
    per_lang_rate = per_lang_compression_rate(langs, lengths, output)
    rates_tensor = torch.stack(list(per_lang_rate.values()))
    return differentiable_gini(rates_tensor), per_lang_rate


def rate_anchor_loss(
    per_lang_rate: dict[str, torch.Tensor], target_rate_by_lang: dict[str, float], eps: float = 1e-6
) -> torch.Tensor:
    """Squared log-ratio penalty pulling each language's rate toward its target."""
    sq_log_diffs = []
    for lang, rate in per_lang_rate.items():
        target = target_rate_by_lang.get(lang)
        if target is None:
            continue
        target_t = torch.tensor(target, dtype=rate.dtype, device=rate.device)
        log_diff = torch.log(rate.clamp_min(eps)) - torch.log(target_t.clamp_min(eps))
        sq_log_diffs.append(log_diff**2)
    if not sq_log_diffs:
        return next(iter(per_lang_rate.values())).sum() * 0.0
    return torch.stack(sq_log_diffs).mean()
