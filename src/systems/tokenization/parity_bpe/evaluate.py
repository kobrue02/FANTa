"""Held-out evaluation of a trained ParityBPE checkpoint."""

import argparse
from typing import Any

from common.eval import cross_tokenizer
from common.eval.cross_tokenizer import InduceSpansFnByLang

from systems.tokenization.parity_bpe import inference
from systems.tokenization.common import induce
from systems.tokenization.parity_bpe import induction


def build_induce_fn_by_lang(
    model: Any, sequences_by_lang: dict[str, list[str | bytes]], args: argparse.Namespace
) -> InduceSpansFnByLang:
    return induce.native_induce_fn_by_lang(induction.induce_spans, model, sequences_by_lang)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return cross_tokenizer.run_eval_cli(argv, "parity_bpe", inference.load_checkpoint, build_induce_fn_by_lang)


if __name__ == "__main__":
    main()
