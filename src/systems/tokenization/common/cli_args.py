"""Argparse helpers shared by the tokenizer CLIs."""

import argparse


def add_vocab_output_args(parser: argparse.ArgumentParser, vocab_prefix: str) -> None:
    """Adds --vocab-out, --vocab-stats-out and --vocab-preview."""
    parser.add_argument("--vocab-out", type=str, default=f"{vocab_prefix}vocab.json")
    parser.add_argument("--vocab-stats-out", type=str, default=f"{vocab_prefix}vocab_stats.json")
    parser.add_argument("--vocab-preview", type=int, default=20)
