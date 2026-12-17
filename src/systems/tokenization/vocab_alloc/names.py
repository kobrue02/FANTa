"""Allocation rule names and file stems of the vocabulary grid search."""

from common.wandb_utils.naming import ALLOCATION_CODES, allocation_code

ALLOCATIONS = tuple(ALLOCATION_CODES)


def size_label(vocab_size: int) -> str:
    """128000 -> '128k'."""
    return f"{vocab_size // 1000}k" if vocab_size and vocab_size % 1000 == 0 else str(vocab_size)


def cell_stem(system: str, vocab_size: int, allocation: str) -> str:
    """File stem of one grid cell."""
    return f"{system}_vs{size_label(vocab_size)}_al{allocation_code(allocation)}"
