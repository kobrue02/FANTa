"""Steps shared by the merge-based tokenizers (bpe, superbpe, parity_bpe)."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

from common.data.sources.corpora import Group
from common.eval import cross_tokenizer, reporting, stability
from common.utils import vocab
from common.utils.vocab import TokenFreqByLang
from common.wandb_utils import run_logging as wl
from systems.tokenization import spec_cli
from systems.tokenization.common import induce

InduceSpans = Callable[..., list[bytes]]


def report_and_finish(
    system: str, cfg: Any, args: argparse.Namespace, data: Any, run: Any, induce_spans: InduceSpans, model: object,
    train_groups: list[Group], token_freq: TokenFreqByLang, final_vocab: set[bytes],
) -> None:
    """Prints the reports after training, writes the vocabulary files and finishes the run."""
    reporting.report_collapse(token_freq, final_vocab)
    reporting.report_fertility(reporting.fertility_by_lang(token_freq, train_groups))  # type: ignore[arg-type]

    sequences_by_lang = stability.sequences_by_lang_from_groups(train_groups)  # type: ignore[arg-type]
    induce_fn_by_lang = induce.native_induce_fn_by_lang(induce_spans, model, sequences_by_lang)
    reporting.report_stability(
        stability.stability_by_lang(induce_fn_by_lang, sequences_by_lang, seed=0)  # type: ignore[arg-type]
    )

    vocab.report_and_save_vocab(token_freq, cfg.vocab_size, args.vocab_out, args.vocab_stats_out, args.vocab_preview)
    spec_cli.finish(system, cfg, args, data, run, token_freq, args.vocab_out)
    run.finish()


def extract_token_freq(train_groups: list[Group], induce_spans: InduceSpans, model: object) -> TokenFreqByLang:
    """Counts token frequencies per language by running the fitted model over its training corpus."""
    token_freq: TokenFreqByLang = defaultdict(Counter)
    for group in train_groups:
        for lang, text in group.items():
            token_freq[lang].update(induce_spans(model, text))
    return token_freq


def post_fit_eval(
    system: str, eval_groups: list[Group], cfg: Any, induce_spans: InduceSpans, model: object, run: Any
) -> dict:
    """Scores the fitted model on a sample of the eval groups and logs the result."""
    eval_sample = cross_tokenizer.sample_eval_groups(eval_groups, cfg.max_eval_samples, seed=0)  # type: ignore[arg-type]
    induce_fn_by_lang = induce.native_induce_fn_by_lang(induce_spans, model, {lang for group in eval_sample for lang in group})
    eval_results = cross_tokenizer.evaluate_on_groups(induce_fn_by_lang, eval_sample, vocab_size=cfg.vocab_size)  # type: ignore[arg-type]
    cross_tokenizer.report_eval(eval_results, label=f"{system} (post-fit)")
    if run is not None:
        run.log(cross_tokenizer.eval_wandb_log_dict(eval_results))
    return eval_results


def log_final(run: Any, token_freq: TokenFreqByLang, final_vocab: set[bytes], eval_results: dict | None, merge_counts: dict[str, int]) -> None:
    """Logs collapse statistics of the vocabulary and the tokenizer's merge counts."""
    avg_span_len, final_vocab_size = reporting.collapse_stats(token_freq, final_vocab)
    wl.log_tokenizer_train(run, token_freq, final_vocab, eval_results)
    run.log(
        {
            "final/vocab_size": final_vocab_size,
            "final/avg_span_length_bytes": avg_span_len,
            "final/char_collapse": int(avg_span_len < 1.2),
            "final/sentence_collapse": int(avg_span_len > 40),
            **merge_counts,
        }
    )
