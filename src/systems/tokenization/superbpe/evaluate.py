"""Held-out evaluation of a trained SuperBPE checkpoint."""

import argparse
from typing import Any

from common.eval import cross_tokenizer
from common.eval.cross_tokenizer import InduceSpansFnByLang
from systems.tokenization.common import induce
from systems.tokenization.superbpe import induction, inference


def build_induce_fn_by_lang(
    model: Any, sequences_by_lang: dict[str, list[str | bytes]], args: argparse.Namespace
) -> InduceSpansFnByLang:
    return induce.native_induce_fn_by_lang(induction.induce_spans, model, sequences_by_lang)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return cross_tokenizer.run_eval_cli(argv, "superbpe", inference.load_checkpoint, build_induce_fn_by_lang)


if __name__ == "__main__":
    main()
