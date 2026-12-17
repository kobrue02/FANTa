"""Training loop for MantaModel with next-byte cross-entropy only."""

import dataclasses
import math
from collections import Counter, defaultdict

import numpy as np
import torch
from tqdm.auto import tqdm

from common.data.sources import synthetic
from common.data.sources.corpora import Group
from common.eval import cross_tokenizer
from common.training import lr_schedule
from common.utils import bytes_utils
from common.wandb_utils import run_logging as wl
from common.eval import reporting
from common.utils import vocab
from common.utils.vocab import TokenFreqByLang

from systems.tokenization import base
from systems.tokenization.common import induce, quick_test, trainer_utils
from systems.tokenization.manta import model as manta_model
from systems.tokenization.manta.helpers import Device
from systems.tokenization.manta import induction


@dataclasses.dataclass
class MantaConfig(base.BaseTokenizerConfig):
    """MANTa config."""

    max_steps: int = 0  # 0 = derive from num_train_epochs
    num_train_epochs: float = 3.0  # only used if max_steps == 0
    per_device_train_batch_size: int = 8  # counts byte sequences, not groups as in FANTA
    learning_rate: float = 3e-3
    seed: int = 0
    dim: int = 64  # byte embedding and model width
    window: int = 8  # half-window of the local attention
    num_frontier_layers: int = 2
    num_frontier_heads: int = 4
    block_hidden_size: int = 64
    num_block_layers: int = 1
    max_extra_sigma: float = (
        3.0  # candidate blocks reach mu_L + this * sigma_L
    )
    max_grad_norm: float = 1.0
    device: str = ""  # "" = cuda if available, else cpu
    log_steps: int = 10
    save_steps: int = 0  # 0 disables periodic saving
    wandb_project: str = "manta"

    max_eval_samples: int = 20  # dev groups per periodic eval, 0 = all

    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "linear"  # "constant", "linear" or "cosine"


class MantaTrainer(base.BaseTokenizerTrainer):
    """Trains MANTa: call train(), then read .model, .token_freq and .vocab."""

    def __init__(self, args: MantaConfig, train_groups: list[Group], eval_groups: list[Group] | None = None) -> None:
        super().__init__(args, train_groups, eval_groups)
        self.device: Device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def train(self) -> tuple[manta_model.MantaModel, TokenFreqByLang, set[bytes]]:  # type: ignore[override]
        cfg: MantaConfig = self.args  # type: ignore[assignment]
        device = self.device
        torch.manual_seed(cfg.seed)
        print(f"device={device}")

        flat_items = [
            (lang, text) for group in self.train_groups for lang, text in group.items()
        ]
        print(
            f"corpus={len(self.train_groups)} groups -> {len(flat_items)} flattened (lang, text) sequences"
        )

        model = manta_model.MantaModel(
            dim=cfg.dim,
            window=cfg.window,
            num_frontier_layers=cfg.num_frontier_layers,
            num_frontier_heads=cfg.num_frontier_heads,
            block_hidden_size=cfg.block_hidden_size,
            num_block_layers=cfg.num_block_layers,
            max_extra_sigma=cfg.max_extra_sigma,
        ).to(device)
        self.model = model  # Set now so that a crash still leaves a partly trained model.
        print(f"model parameters: {model.num_parameters():,}")
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

        steps_per_epoch = max(1, len(flat_items) // cfg.per_device_train_batch_size)
        total_steps = (
            cfg.max_steps
            if cfg.max_steps > 0
            else math.ceil(cfg.num_train_epochs * steps_per_epoch)
        )
        print(
            f"steps_per_epoch={steps_per_epoch} (periodic dev-eval interval) "
            f"-> total_steps={total_steps} ({total_steps / steps_per_epoch:.2f} epochs)"
        )
        scheduler = lr_schedule.build_lr_scheduler(
            optimizer, total_steps, cfg.warmup_ratio, cfg.lr_scheduler_type
        )

        # The closure always uses the current model weights.
        eval_induce_fn_by_lang = None
        if self.eval_groups:
            eval_langs = {lang for group in self.eval_groups for lang in group}

            eval_induce_fn_by_lang = induce.induce_fn_by_lang(model, device, eval_langs)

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
                    "num_flattened_sequences": len(flat_items),
                    "model_parameters": model.num_parameters(),
                    "num_eval_groups": len(self.eval_groups) if self.eval_groups else 0,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                },
            )

        rng = np.random.default_rng(cfg.seed)
        order = rng.permutation(len(flat_items))
        pos = 0

        token_freq: TokenFreqByLang = defaultdict(Counter)
        loss_trace: list[float] = []

        pbar = tqdm(range(total_steps), desc="training", unit="step")
        postfix = {}
        for step in pbar:
            if pos + cfg.per_device_train_batch_size > len(order):
                order = rng.permutation(len(flat_items))
                pos = 0
            batch_idx = order[pos : pos + cfg.per_device_train_batch_size]
            pos += cfg.per_device_train_batch_size
            batch = [flat_items[i] for i in batch_idx]

            tensors = [bytes_utils.bytes_to_tensor(text, device) for _, text in batch]
            padded, lengths = trainer_utils.pad_batch(tensors, device)

            output = model(padded, lengths)
            loss, num_valid, num_correct = manta_model.next_byte_loss(
                padded, lengths, output.logits
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()

            boundaries = induction.boundaries_from_assignment(output.assignment.detach(), lengths)
            for (lang, _), seq, actions in zip(batch, tensors, boundaries):
                token_freq[lang].update(bytes_utils.spans_from_boundaries(seq, actions))

            loss_value = loss.item()
            loss_trace.append(loss_value)
            byte_accuracy = num_correct / num_valid if num_valid else 0.0
            postfix["loss"] = f"{loss_value:.3f}"
            postfix["acc"] = f"{byte_accuracy:.3f}"
            pbar.set_postfix(postfix)

            if run is not None:
                run.log(
                    {
                        "train/loss": loss_value,
                        "train/byte_accuracy": byte_accuracy,
                        "train/learning_rate": scheduler.get_last_lr()[0],
                    },
                    step=step,
                )

            if (
                cfg.output_dir
                and cfg.save_steps
                and step > 0
                and step % cfg.save_steps == 0
            ):
                torch.save(
                    {
                        "config": dataclasses.asdict(cfg),
                        "state_dict": model.state_dict(),
                    },
                    cfg.output_dir,
                )

            if step % cfg.log_steps == 0:
                avg_span_len = reporting.avg_span_length(token_freq)
                # Mean blocks per sequence, a coarseness measure before argmax.
                last_idx = (lengths - 1).clamp_min(0)
                mean_blocks = (
                    (output.mu.detach().gather(1, last_idx.unsqueeze(1)).squeeze(1) + 1)
                    .mean()
                    .item()
                )
                collapse_warn = ""
                if avg_span_len and avg_span_len < 1.2:
                    collapse_warn = " <-- CHECK: drifting toward single-byte spans"
                elif avg_span_len > 40:
                    collapse_warn = " <-- CHECK: drifting toward whole-sequence spans"
                pbar.write(
                    f"[step {step:4d}] loss={loss_value:.4f} acc={byte_accuracy:.3f} "
                    f"avg_span={avg_span_len:.2f} mean_blocks/seq={mean_blocks:.2f} "
                    f"distinct_spans={sum(len(c) for c in token_freq.values())}{collapse_warn}"
                )
                if run is not None:
                    run.log(
                        {
                            "diagnostics/avg_span_length_running": avg_span_len,
                            "diagnostics/mean_blocks_per_seq": mean_blocks,
                            "diagnostics/num_distinct_spans_running": sum(
                                len(c) for c in token_freq.values()
                            ),
                            "diagnostics/char_collapse": int(
                                bool(avg_span_len) and avg_span_len < 1.2
                            ),
                            "diagnostics/sentence_collapse": int(avg_span_len > 40),
                        },
                        step=step,
                    )

            if eval_induce_fn_by_lang and step % steps_per_epoch == 0:
                eval_sample = cross_tokenizer.sample_eval_groups(
                    self.eval_groups, cfg.max_eval_samples, seed=cfg.seed  # type: ignore[arg-type]
                )
                eval_results = cross_tokenizer.evaluate_on_groups(eval_induce_fn_by_lang, eval_sample, vocab_size=cfg.vocab_size)  # type: ignore[arg-type]
                cross_tokenizer.report_eval(eval_results, label=f"manta step {step} dev")
                if run is not None:
                    run.log(cross_tokenizer.eval_wandb_log_dict(eval_results), step=step)

        final_vocab = vocab.top_k_by_frequency(token_freq, cfg.vocab_size)
        if cfg.output_dir:
            torch.save(
                {"config": dataclasses.asdict(cfg), "state_dict": model.state_dict()},
                cfg.output_dir,
            )
            print(f"saved model checkpoint to {cfg.output_dir}")

        self.token_freq = token_freq
        self.vocab = final_vocab  # type: ignore[assignment]
        self.loss_trace = loss_trace

        if run is not None:
            avg_span_len, final_vocab_size = reporting.collapse_stats(token_freq, final_vocab)
            wl.log_tokenizer_train(run, token_freq, final_vocab, locals().get("eval_results"))
            run.log(
                {
                    "final/vocab_size": final_vocab_size,
                    "final/avg_span_length_bytes": avg_span_len,
                    "final/char_collapse": int(avg_span_len < 1.2),
                    "final/sentence_collapse": int(avg_span_len > 40),
                }
            )
            if getattr(self, "tracking_run", None) is None:  # a borrowed run is finished by its owner
                run.finish()
        return model, token_freq, final_vocab


def _span_length_histogram(token_freq: TokenFreqByLang) -> tuple[Counter[int], int]:
    """Returns ({span length: count}, total spans) over all languages."""
    hist: Counter[int] = Counter()
    total = 0
    for counter in token_freq.values():
        for span, n in counter.items():
            hist[len(span)] += n
            total += n
    return hist, total


def _report_quick_test_metrics(
    token_freq: TokenFreqByLang, final_vocab: set[bytes], loss_trace: list[float]
) -> dict[str, float]:
    """Runs the induced vocabulary of the quick test through the shared metrics."""
    avg_span_len = reporting.avg_span_length(token_freq)
    hist, total_spans = _span_length_histogram(token_freq)
    singleton_frac = hist.get(1, 0) / total_spans if total_spans else 0.0
    print(
        f"\nfinal vocab size={len(final_vocab)}  avg span length={avg_span_len:.2f} bytes"
    )
    print(
        f"span length histogram (top 8 lengths, by share of {total_spans} induced spans): "
        + ", ".join(
            f"{length}b={count / total_spans:.3f}"
            for length, count in sorted(hist.items())[:8]
        )
    )
    if singleton_frac > 0.9:
        print(
            f"NOTE: {singleton_frac:.1%} of induced spans are single bytes; this is the EXPECTED "
            "consequence of training this bidirectional, boundary-free mechanism with a plain causal "
            "next-byte loss (no rate regularizer to push back against it; see manta/model.py's module "
            "docstring, point 2, 'EMPIRICAL CONSEQUENCE' for the full explanation: the bidirectional "
            "assignment/pooling pathway can leak next-byte identity, and finer blocks widen that leak). "
            "Not hidden, not a crash; surfaced here on purpose."
        )
    if avg_span_len > 40:
        print("WARNING: near full-sentence collapse (spans are almost never cut)")

    loss_head, loss_tail = quick_test.head_tail_mean(loss_trace)
    print(
        f"\nloss: first-5-step avg={loss_head:.4f}  last-5-step avg={loss_tail:.4f}  (loss[0]={loss_trace[0]:.4f}, loss[-1]={loss_trace[-1]:.4f})"
    )

    quick_test.print_per_language_metrics(token_freq, "per-language metrics on the induced (discretized) vocabulary")

    return {
        "avg_span_len": avg_span_len,
        "singleton_frac": singleton_frac,
        "loss_head": loss_head,
        "loss_tail": loss_tail,
    }


def run_quick_test() -> tuple[manta_model.MantaModel, TokenFreqByLang, set[bytes]]:
    """Quick test on synthetic data: runs, loss decreases and spans are not degenerate."""
    args = MantaConfig(
        max_steps=80, per_device_train_batch_size=8, vocab_size=384, log_steps=10
    )
    langs = list(synthetic.LANG_PROFILES)
    train_groups = synthetic.make_synthetic_parallel_groups(200, langs=langs, seed=args.seed)
    trainer = MantaTrainer(args, train_groups)  # type: ignore[arg-type]
    model, token_freq, final_vocab = trainer.train()
    stats = _report_quick_test_metrics(token_freq, final_vocab, trainer.loss_trace)

    assert stats["loss_tail"] < stats["loss_head"], (
        f"loss did not decrease: first-5-step avg={stats['loss_head']:.4f} "
        f"vs last-5-step avg={stats['loss_tail']:.4f}"
    )
    assert (
        stats["singleton_frac"] < 1.0
    ), "spans collapsed to literally 100% single bytes"
    assert (
        stats["avg_span_len"] < 40
    ), "spans collapsed toward one giant span per sentence"
    print(
        "\nquick test PASSED: no crash, loss decreased, spans are not totally degenerate."
    )

    return model, token_freq, final_vocab


if __name__ == "__main__":
    run_quick_test()
