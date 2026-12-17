"""Held-out evaluation of a trained BPE checkpoint."""

import argparse
from typing import Any

from common.eval import cross_tokenizer
from common.eval.cross_tokenizer import InduceSpansFnByLang

from systems.tokenization.bpe import inference
from systems.tokenization.common import induce
from systems.tokenization.bpe import induction
from systems.tokenization.bpe import train

_EVAL_DATA_SOURCE_HELP = (
    "'bouquet' (default): BOUQuET DEV, for tuning/exploratory comparisons; "
    "'bouquet_test': BOUQuET TEST, the held-out split; reserve for final reported numbers; "
    "'synthetic': a small real-text placeholder (not common.data.sources.synthetic's byte generator; "
    "see bpe/train.py), for a quick check with no network access"
)


def build_induce_fn_by_lang(
    model: Any, sequences_by_lang: dict[str, list[str | bytes]], args: argparse.Namespace
) -> InduceSpansFnByLang:
    return induce.native_induce_fn_by_lang(induction.induce_spans, model, sequences_by_lang)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return cross_tokenizer.run_eval_cli(
        argv,
        "bpe",
        inference.load_checkpoint,
        build_induce_fn_by_lang,
        eval_data_source_help=_EVAL_DATA_SOURCE_HELP,
        synthetic_groups=train._QUICK_TEST_GROUPS,  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    main()
