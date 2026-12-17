"""Fitting loop for Parity-aware BPE, which requires a dev set."""

import dataclasses
from collections import defaultdict

from common.data.sources.corpora import Group
from common.eval import reporting
from common.utils.vocab import TokenFreqByLang
from common.utils import vocab

from systems.tokenization import base
from systems.tokenization.common import bpe_family
from systems.tokenization.common import quick_test
from systems.tokenization.common.quick_test import QUICK_TEST_GROUPS as _QUICK_TEST_GROUPS
from systems.tokenization.parity_bpe import model as parity_bpe_model
from systems.tokenization.parity_bpe import induction


def _sentences_by_lang(groups: list[Group]) -> dict[str, list[str | bytes]]:
    """Collects the sentences of the groups per language."""
    out: dict[str, list[str | bytes]] = defaultdict(list)
    for group in groups:
        for lang, text in group.items():
            out[lang].append(text)
    return dict(out)


@dataclasses.dataclass
class ParityBPEConfig(base.BaseTokenizerConfig):
    """ParityBPE config; output_dir is the path of the tokenizer JSON file."""

    wandb_project: str = "parity_bpe"
    num_global_merges: int = 0  # 0 = parity-aware from the start, >0 = that many global merges first ("hybrid")
    use_moving_window: bool = False  # the "window" variant
    window_size: int = 100
    alpha: float = 2.0
    min_frequency: int = 2  # a language stops merging below this pair count
    skip_exhausted_languages: bool = False  # continue with the next-worst language instead of stopping
    checkpoint_dir: str = ""
    checkpoint_every: int = 500
    # 0 scores all eval groups.
    max_eval_samples: int = 0


class ParityBPETrainer(base.BaseTokenizerTrainer):
    """Trains Parity-aware BPE; eval_groups is required."""

    def train(self) -> tuple[parity_bpe_model.ParityBPEModel, TokenFreqByLang, set[bytes]]:  # type: ignore[override]
        cfg: ParityBPEConfig = self.args  # type: ignore[assignment]
        if not self.eval_groups:
            raise ValueError(
                "ParityBPETrainer needs a non-empty dev set (eval_groups); parity-aware BPE's "
                "own fairness mechanism has no meaningful way to run without one (see "
                "parity_bpe.model's module docstring). Use a data spec with a dev "
                "role, or supply eval_groups directly if calling this trainer programmatically."
            )

        sentences_by_lang = _sentences_by_lang(self.train_groups)
        dev_sentences_by_lang = _sentences_by_lang(self.eval_groups)
        print(
            f"corpus={len(self.train_groups)} groups -> {sum(len(v) for v in sentences_by_lang.values())} "
            f"flattened sentences across {len(sentences_by_lang)} languages "
            f"(dev: {len(self.eval_groups)} groups -> {len(dev_sentences_by_lang)} languages)"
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
                    "num_eval_groups": len(self.eval_groups),
                    "num_train_langs": len(sentences_by_lang),
                },
            )

        model = parity_bpe_model.fit_parity_bpe(
            sentences_by_lang, dev_sentences_by_lang, cfg.vocab_size,
            num_global_merges=cfg.num_global_merges,
            use_moving_window=cfg.use_moving_window,
            window_size=cfg.window_size, alpha=cfg.alpha,
            min_frequency=cfg.min_frequency,
            verbose=True,
            checkpoint_dir=cfg.checkpoint_dir or None, checkpoint_every=cfg.checkpoint_every,
            skip_exhausted_languages=cfg.skip_exhausted_languages,
        )
        self.model = model
        print(f"learned vocabulary of {model.num_parameters()} tokens")

        token_freq = bpe_family.extract_token_freq(self.train_groups, induction.induce_spans, model)

        final_vocab = vocab.top_k_by_frequency(token_freq, cfg.vocab_size)
        self.token_freq = token_freq
        self.vocab = final_vocab  # type: ignore[assignment]

        if cfg.output_dir:
            model.tokenizer.save(cfg.output_dir)
            print(f"saved model checkpoint to {cfg.output_dir}")

        eval_results = bpe_family.post_fit_eval("parity_bpe", self.eval_groups, cfg, induction.induce_spans, model, run)

        if run is not None:
            bpe_family.log_final(run, token_freq, final_vocab, eval_results, {"final/num_merges": model.num_parameters()})
            if getattr(self, "tracking_run", None) is None:  # a borrowed run is finished by its owner
                run.finish()

        return model, token_freq, final_vocab


def _report_quick_test_metrics(
    model: parity_bpe_model.ParityBPEModel, token_freq: TokenFreqByLang, final_vocab: set[bytes]
) -> dict[str, float]:
    """Runs the induced vocabulary of the quick test through the shared metrics."""
    avg_span_len = reporting.avg_span_length(token_freq)
    print(
        f"\nfinal vocab size={len(final_vocab)}  avg span length={avg_span_len:.2f} bytes  "
        f"learned vocabulary size={model.num_parameters()}"
    )

    gini = quick_test.print_per_language_metrics(token_freq)

    return {"avg_span_len": avg_span_len, "gini": gini}


def run_quick_test() -> tuple[parity_bpe_model.ParityBPEModel, TokenFreqByLang, set[bytes]]:
    """Quick test: runs end to end and learns merges."""
    args = ParityBPEConfig(vocab_size=320)
    trainer = ParityBPETrainer(args, _QUICK_TEST_GROUPS, eval_groups=_QUICK_TEST_GROUPS)  # type: ignore[arg-type]
    model, token_freq, final_vocab = trainer.train()
    _report_quick_test_metrics(model, token_freq, final_vocab)

    assert model.num_parameters() > 256, "no merges learned beyond the base byte alphabet"
    print("\nParity-aware BPE quick test passed.")
    return model, token_freq, final_vocab


if __name__ == "__main__":
    run_quick_test()
