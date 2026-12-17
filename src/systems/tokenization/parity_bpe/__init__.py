"""Parity-aware BPE (Foroutan et al. 2026), wrapping the official implementation in .vendor."""

from systems.tokenization.parity_bpe import model
from systems.tokenization.parity_bpe import induction
from systems.tokenization.parity_bpe import train

__all__ = [
    "ParityBPEModel",
    "fit_parity_bpe",
    "induce_spans",
    "ParityBPEConfig",
    "ParityBPETrainer",
    "run_quick_test",
]
