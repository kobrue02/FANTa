"""Fitting loop for the byte-level BPE tokenizer."""

import dataclasses
from collections.abc import Iterable

from common.data.sources.corpora import Group
from common.eval import reporting
from common.utils.vocab import TokenFreqByLang
from common.utils import vocab

from systems.tokenization import base
from systems.tokenization.common import bpe_family
from systems.tokenization.common import quick_test
from systems.tokenization.common.quick_test import QUICK_TEST_GROUPS as _QUICK_TEST_GROUPS
from systems.tokenization.bpe import model as bpe_model
from systems.tokenization.bpe import induction


@dataclasses.dataclass
class BPEConfig(base.BaseTokenizerConfig):
    """BPE config; output_dir is the path of the tokenizer JSON file."""

    wandb_project: str = "bpe"
    # 0 scores all eval groups.
    max_eval_samples: int = 0


class BPETrainer(base.BaseTokenizerTrainer):
    """Trains BPE; optional fit_sentences streams the fit corpus instead of flattening train_groups."""

    def __init__(
        self,
        args: BPEConfig,
        train_groups: list[Group],
        eval_groups: list[Group] | None = None,
        fit_sentences: Iterable[str | bytes] | None = None,
    ) -> None:
        super().__init__(args, train_groups, eval_groups)
        self.fit_sentences = fit_sentences

    def train(self) -> tuple[bpe_model.BPEModel, TokenFreqByLang, set[bytes]]:  # type: ignore[override]
        cfg: BPEConfig = self.args  # type: ignore[assignment]
        streaming_fit = self.fit_sentences is not None
        sentences: Iterable[str | bytes] = (
            self.fit_sentences  # type: ignore[assignment]
            if streaming_fit
            else [text for group in self.train_groups for text in group.values()]
        )
        if streaming_fit:
            print(
                f"corpus=streaming fit (reporting/eval below use the separate "
                f"{len(self.train_groups)}-group sample)"
            )
        else:
            print(
                f"corpus={len(self.train_groups)} groups -> {len(sentences)} flattened sentences"  # type: ignore[arg-type]
            )

        # The CLI may set self.tracking_run, which then replaces our own wandb.init.
        run = getattr(self, "tracking_run", None)
        if run is None and cfg.use_wandb:
            import wandb

            run = wandb.init(  # type: ignore[attr-defined]
                project=cfg.wandb_project,
                name=cfg.run_name or None,
                config={
                    **dataclasses.asdict(cfg),
                    "num_train_groups": len(self.train_groups),
                    "num_sentences": "streaming" if streaming_fit else len(sentences),  # type: ignore[arg-type]
                    "num_eval_groups": len(self.eval_groups) if self.eval_groups else 0,
                },
            )

        model = bpe_model.fit_bpe(sentences, cfg.vocab_size)
        self.model = model
        print(f"learned vocabulary of {model.num_parameters()} tokens")

        token_freq = bpe_family.extract_token_freq(self.train_groups, induction.induce_spans, model)

        final_vocab = vocab.top_k_by_frequency(token_freq, cfg.vocab_size)
        self.token_freq = token_freq
        self.vocab = final_vocab  # type: ignore[assignment]

        if cfg.output_dir:
            model.tokenizer.save(cfg.output_dir)
            print(f"saved model checkpoint to {cfg.output_dir}")

        eval_results = None
        if self.eval_groups:
            eval_results = bpe_family.post_fit_eval("bpe", self.eval_groups, cfg, induction.induce_spans, model, run)

        if run is not None:
            bpe_family.log_final(run, token_freq, final_vocab, eval_results, {"final/num_merges": model.num_parameters()})
            if getattr(self, "tracking_run", None) is None:  # a borrowed run is finished by its owner
                run.finish()

        return model, token_freq, final_vocab


def _report_quick_test_metrics(
    model: bpe_model.BPEModel, token_freq: TokenFreqByLang, final_vocab: set[bytes]
) -> dict[str, float]:
    """Runs the induced vocabulary of the quick test through the shared metrics."""
    avg_span_len = reporting.avg_span_length(token_freq)
    print(
        f"\nfinal vocab size={len(final_vocab)}  avg span length={avg_span_len:.2f} bytes  "
        f"learned vocabulary size={model.num_parameters()}"
    )

    gini = quick_test.print_per_language_metrics(token_freq)

    return {"avg_span_len": avg_span_len, "gini": gini}


def run_quick_test() -> tuple[bpe_model.BPEModel, TokenFreqByLang, set[bytes]]:
    """Quick test on real text: runs end to end and learns a vocabulary."""
    args = BPEConfig(vocab_size=320)
    trainer = BPETrainer(args, _QUICK_TEST_GROUPS)  # type: ignore[arg-type]
    model, token_freq, final_vocab = trainer.train()
    _report_quick_test_metrics(model, token_freq, final_vocab)

    assert model.num_parameters() > 256, "no merges learned beyond the base byte alphabet"
    print("\nBPE quick test passed.")
    return model, token_freq, final_vocab


if __name__ == "__main__":
    run_quick_test()
