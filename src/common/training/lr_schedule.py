"""Learning-rate scheduling shared by every trainer, following HF Trainer conventions."""

import math

import torch


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
    scheduler_type: str = "linear",
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build a linear warmup then constant, linear or cosine decay scheduler, stepped once per optimizer step."""
    warmup_steps = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0

    if scheduler_type not in ("constant", "linear", "cosine"):
        raise ValueError(
            f"unknown lr_scheduler_type {scheduler_type!r}; expected one of "
            "'constant', 'linear', 'cosine'"
        )

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return step / warmup_steps
        if scheduler_type == "constant":
            return 1.0
        remaining = max(1, total_steps - warmup_steps)
        progress = min(1.0, (step - warmup_steps) / remaining)
        if scheduler_type == "linear":
            decay = 1.0 - progress
        else:
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
