"""Held-out evaluation of a trained MANTa checkpoint."""

import argparse
from typing import Any

from common.eval import cross_tokenizer
from common.eval.cross_tokenizer import InduceSpansFnByLang

from systems.tokenization.manta import inference
from systems.tokenization.manta import model as manta_model
from systems.tokenization.common import induce


def build_induce_fn_by_lang(
    model: manta_model.MantaModel, sequences_by_lang: dict[str, list[str | bytes]], args: argparse.Namespace
) -> InduceSpansFnByLang:
    return induce.induce_fn_by_lang(model, args.device, sequences_by_lang)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return cross_tokenizer.run_eval_cli(argv, "manta", inference.load_checkpoint, build_induce_fn_by_lang)


if __name__ == "__main__":
    main()
