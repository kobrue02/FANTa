"""Fitting loop for SuperBPE, a single pass over corpus statistics."""

import dataclasses

from common.utils import vocab
from common.data.sources import synthetic
from common.eval import reporting
from common.utils.vocab import TokenFreqByLang
from systems.tokenization import base
from systems.tokenization.common import bpe_family
from systems.tokenization.common import quick_test
from systems.tokenization.superbpe import model as superbpe_model
from systems.tokenization.superbpe import induction


@dataclasses.dataclass
class SuperBPEConfig(base.BaseTokenizerConfig):
    """SuperBPE config."""

    wandb_project: str = "superbpe"
    # our own choice, not the paper's best config
    transition_fraction: float = 0.8
    # 0 scores all eval groups.
    max_eval_samples: int = 0
    # print merge progress, the only progress signal
    verbose: bool = True
    # "" disables resuming
    checkpoint_dir: str = ""


class SuperBPETrainer(base.BaseTokenizerTrainer):
    """Trains SuperBPE: call train(), then read .model, .token_freq and .vocab."""

    def train(self) -> tuple[superbpe_model.SuperBPEModel, TokenFreqByLang, set[bytes]]:  # type: ignore[override]
        cfg: SuperBPEConfig = self.args  # type: ignore[assignment]
        sentences = [text for group in self.train_groups for text in group.values()]
        print(
            f"corpus={len(self.train_groups)} groups -> {len(sentences)} flattened sentences"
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
                    "num_sentences": len(sentences),
                    "num_eval_groups": len(self.eval_groups) if self.eval_groups else 0,
                },
            )

        model = superbpe_model.fit_superbpe(
            sentences, cfg.vocab_size, cfg.transition_fraction, verbose=cfg.verbose,
            checkpoint_dir=cfg.checkpoint_dir or None,
        )
        self.model = model
        print(
            f"learned {len(model.merges)} merges "
            f"({model.num_stage1_merges} stage1 within-word, "
            f"{len(model.merges) - model.num_stage1_merges} stage2 superword)"
        )

        token_freq = bpe_family.extract_token_freq(self.train_groups, induction.induce_spans, model)

        final_vocab = vocab.top_k_by_frequency(token_freq, cfg.vocab_size)
        self.token_freq = token_freq
        self.vocab = final_vocab  # type: ignore[assignment]

        if cfg.output_dir:
            import torch

            torch.save(
                {
                    "config": dataclasses.asdict(cfg),
                    "merges": model.merges,
                    "id_to_bytes": model.id_to_bytes,
                    "num_stage1_merges": model.num_stage1_merges,
                },
                cfg.output_dir,
            )
            print(f"saved model checkpoint to {cfg.output_dir}")

        eval_results = None
        if self.eval_groups:
            eval_results = bpe_family.post_fit_eval("superbpe", self.eval_groups, cfg, induction.induce_spans, model, run)

        if run is not None:
            bpe_family.log_final(run, token_freq, final_vocab, eval_results, {"final/num_merges": len(model.merges), "final/num_stage1_merges": model.num_stage1_merges})
            if getattr(self, "tracking_run", None) is None:  # a borrowed run is finished by its owner
                run.finish()

        return model, token_freq, final_vocab


def _report_quick_test_metrics(
    model: superbpe_model.SuperBPEModel, token_freq: TokenFreqByLang, final_vocab: set[bytes]
) -> dict[str, float]:
    """Runs the induced vocabulary of the quick test through the shared metrics."""
    avg_span_len = reporting.avg_span_length(token_freq)
    print(
        f"\nfinal vocab size={len(final_vocab)}  avg span length={avg_span_len:.2f} bytes  "
        f"merges learned={len(model.merges)} "
        f"({model.num_stage1_merges} stage1, {len(model.merges) - model.num_stage1_merges} stage2)"
    )

    gini = quick_test.print_per_language_metrics(token_freq)

    return {"avg_span_len": avg_span_len, "gini": gini}


def run_quick_test() -> tuple[superbpe_model.SuperBPEModel, TokenFreqByLang, set[bytes]]:
    """Quick test: runs end to end and learns merges."""
    args = SuperBPEConfig(vocab_size=320, verbose=False)
    train_groups = synthetic.make_synthetic_parallel_groups(200, langs=list(synthetic.LANG_PROFILES), seed=0)
    trainer = SuperBPETrainer(args, train_groups)  # type: ignore[arg-type]
    model, token_freq, final_vocab = trainer.train()
    _report_quick_test_metrics(model, token_freq, final_vocab)

    assert len(model.merges) > 0, "no merges learned at all"
    print("\nSuperBPE quick test passed.")
    return model, token_freq, final_vocab


if __name__ == "__main__":
    run_quick_test()
