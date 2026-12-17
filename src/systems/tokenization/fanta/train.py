"""FANTA training loop: next-byte CE plus a Gini fairness penalty and a per-language rate anchor."""

import copy
import dataclasses
import json
import math
from collections import Counter, defaultdict

import numpy as np
import torch
from tqdm.auto import tqdm

from common.utils import bytes_utils
from common.data.sources import synthetic
from common.data.sources.corpora import Group
from common.eval import cross_tokenizer
from common.training import lr_schedule
from common.eval import parity
from common.eval import reporting
from common.utils import vocab
from common.wandb_utils import run_logging as wl
from common.utils.vocab import TokenFreqByLang

from systems.tokenization import base
from systems.tokenization.common import induce, quick_test, trainer_utils
from systems.tokenization.fanta import model as fanta_model
from systems.tokenization.fanta import morph_loss
from systems.tokenization.fanta import induction
from systems.tokenization.fanta import spec_data as fanta_spec
from systems.tokenization.manta.helpers import Device


@dataclasses.dataclass
class FantaConfig(base.BaseTokenizerConfig):
    """FANTA config; per_device_train_batch_size counts parallel-sentence groups."""

    max_steps: int = 0  # 0 = derive from num_train_epochs
    num_train_epochs: float = 3.0  # only used if max_steps == 0
    per_device_train_batch_size: int = 8  # counts groups, not sequences
    group_sample_size: int = 24  # max languages sampled per group and step
    group_concat_size: int = 1  # groups concatenated per language into one sequence, 1 disables
    learning_rate: float = 3e-3
    seed: int = 0

    lambda_fair: float = 1.0  # weight of the Gini fairness penalty

    anchor_lang: str = "eng"  # pivot language for scaling the rate targets
    target_rate_anchor: float = 4.0  # target bytes per token of the anchor language
    target_rate_floor: float = 1.0
    # Floor and ceiling guard against degenerate parity ratios.
    target_rate_ceiling: float = 64.0
    lambda_rate: float = 2.0  # must be large from the start, since collapse happens within a few steps

    dim: int = 64
    window: int = 8
    num_frontier_layers: int = 2
    num_frontier_heads: int = 4
    block_hidden_size: int = 64
    num_block_layers: int = 1
    max_extra_sigma: float = 3.0
    max_grad_norm: float = 1.0
    max_seq_length: int = 0  # max bytes per sequence, 0 disables truncation

    device: str = ""  # "" = cuda if available, else cpu
    log_steps: int = 10
    save_steps: int = 0  # 0 disables periodic saving

    wandb_project: str = "fanta"

    max_eval_samples: int = 20  # dev groups per periodic eval, 0 = all

    morphology_gold_dir: str = ""  # "" disables morphology eval
    max_morphology_words: int = 200  # gold words scored per language and eval

    lambda_morph: float = 0.0  # weight of the morphological boundary loss, 0 = off
    morph_holdout_frac: float = 0.2
    morph_holdout_langs: str = ""  # comma-separated languages held out entirely
    morph_every: int = 1
    morph_words_per_doc: int = 16
    morph_docs_per_step: int = 8
    morph_mode: str = "pseudo"  # "pseudo", "context" or "both", see fanta.morph_loss
    morph_context_weight: float = 0.5  # weight of the context term in "both" mode
    morph_context_max_words_per_lang: int = 0  # 0 = all

    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "linear"  # "constant", "linear" or "cosine"

    early_stopping_patience: int = 0  # dev evals without improvement before stopping, 0 disables
    early_stopping_min_delta: float = 0.0


def _build_concat_index(train_groups: list[Group]) -> dict[frozenset[str], list[int]]:
    """Indexes group positions by their set of language keys."""
    index: dict[frozenset[str], list[int]] = defaultdict(list)
    for i, group in enumerate(train_groups):
        index[frozenset(group.keys())].append(i)
    return index


def _concat_texts(pieces: list[str] | list[bytes]) -> str | bytes:
    """Joins texts of one language, either all bytes or all str."""
    if len(pieces) == 1:
        return pieces[0]
    sep = b" " if isinstance(pieces[0], bytes) else " "
    return sep.join(pieces)  # type: ignore[type-var,arg-type]


class FantaTrainer(base.BaseTokenizerTrainer):
    """Trains FANTA: call train(), then read .model, .token_freq and .vocab."""

    def __init__(
        self, args: FantaConfig, train_groups: list[Group], eval_groups: list[Group] | None = None,
        spec_data: fanta_spec.SpecData | None = None,
    ) -> None:
        """Args:
            spec_data: if given, batches mix its anchor groups with mix text.
        """
        super().__init__(args, train_groups, eval_groups)
        self.device: Device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.spec_data = spec_data
        self.run = None  # set in train() on the spec path
        self.summary: dict = {}  # final metrics for the result JSON

    def _report_context(self, morph: morph_loss.MorphSupervision, sd, cfg: FantaConfig) -> None:
        """Reports the in-context gold lookup at start-up."""
        ctx = morph.context
        if morph.mode == "context":
            print("[fanta] morph_mode=context: morph_every/morph_docs_per_step/morph_words_per_doc are ignored")
        if sd is not None:
            texts = {k: v for k, v in sd.text_by_lang.items()}
            for g in sd.anchor_groups:
                for k, v in g.items():
                    texts.setdefault(k, []).append(v)
        else:
            texts = {}
            for g in self.train_groups[:5000]:
                for k, v in g.items():
                    texts.setdefault(k, []).append(v)
        cov = ctx.coverage_sample(texts)
        sizes = ctx.sizes()
        print(f"[fanta] morph context lookup: {sum(sizes.values())} words in {len(sizes)} keys; "
              f"{100 * cov['share']:.1f}% occur in a sample of the text pool; no rows for gold keys {cov['gold_langs_without_text']}; "
              f"unmapped gold keys {ctx.unmapped}")
        print(f"[fanta] morph context lookup per key: {sizes}")
        if sd is not None and sd.morph_protocol is not None:
            sd.morph_protocol.update({
                "morph_mode": morph.mode, "morph_context_weight": morph.ctx_weight,
                "morph_context_max_words_per_lang": cfg.morph_context_max_words_per_lang,
                "context_lookup_words": sizes, "context_coverage_sample_share": cov["share"],
                "context_gold_keys_without_rows": cov["gold_langs_without_text"], "context_unmapped_gold_keys": ctx.unmapped,
            })

    def _save(self, cfg: FantaConfig, model, provenance: dict | None) -> None:
        """Saves the checkpoint, with provenance on the spec path."""
        payload = {"config": morph_loss.config_dict(cfg), "state_dict": model.state_dict()}
        if provenance is not None:
            payload["provenance"] = provenance
            with open(cfg.output_dir + ".provenance.json", "w", encoding="utf-8") as f:
                json.dump(provenance, f, indent=2, default=str)
        torch.save(payload, cfg.output_dir)

    def train(self) -> tuple[fanta_model.MantaModel, TokenFreqByLang, set[bytes], list[float], list[float]]:  # type: ignore[override]
        cfg: FantaConfig = self.args  # type: ignore[assignment]
        device = self.device
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        print(f"device={device}")

        model = fanta_model.MantaModel(
            dim=cfg.dim,
            window=cfg.window,
            num_frontier_layers=cfg.num_frontier_layers,
            num_frontier_heads=cfg.num_frontier_heads,
            block_hidden_size=cfg.block_hidden_size,
            num_block_layers=cfg.num_block_layers,
            max_extra_sigma=cfg.max_extra_sigma,
        ).to(device)
        self.model = model
        print(f"model parameters: {model.num_parameters():,}")
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

        sd = self.spec_data
        if sd is not None:
            if cfg.anchor_lang == "eng":  # spec keys are canonical, so English is `en`
                cfg.anchor_lang = "en"
                print("[fanta] spec path: anchor_lang 'eng' -> canonical 'en'")
            if cfg.group_concat_size > 1:
                print("[fanta] spec path ignores group_concat_size")
            if sd.opts.fairness_all_anchor_langs:
                sd.policy = sd.policy.with_all_anchor_langs(sd.anchor_groups, cfg.anchor_lang, sd.opts.fairness_min_anchor_groups)
                print(f"[fanta] fairness_all_anchor_langs ON: {len(sd.policy.keys)} fairness/rate keys; CE-only for lack of >= "
                      f"{sd.opts.fairness_min_anchor_groups} {cfg.anchor_lang!r}-paired anchor groups: {len(sd.policy.excluded_no_target)} "
                      f"{sorted(sd.policy.excluded_no_target)}")
            target_rate_by_lang, target_info = fanta_spec.anchor_targets(sd.anchor_groups, cfg, sd.policy.keys)
            if sd.opts.rate_anchor_on_text:
                no_text_target = sorted(k for k in sd.text_by_lang if k not in target_rate_by_lang)
                print(f"[fanta] rate_anchor_on_text ON: the rate anchor also acts on text rows of {len(sd.text_by_lang) - len(no_text_target)} "
                      f"languages; text languages without a target stay unconstrained: {len(no_text_target)} {no_text_target[:20]}")
            if target_info["anchor_used"] != cfg.anchor_lang:
                print(f"[fanta] anchor {cfg.anchor_lang!r} absent from the anchor groups; using {target_info['anchor_used']!r}")
            print(
                f"[fanta] fairness/rate over {len(sd.policy.keys)} in-mix/allow-listed keys; excluded from both "
                f"(CE only): {len(sd.policy.excluded)} {sorted(sd.policy.excluded)[:20]}; unpaired with anchor: "
                f"{len(target_info['unpaired_keys'])}"
            )
            for role, norm in sd.normalization.items():
                for part, rep in norm.items():
                    if rep["excluded"] or rep["merged"]:
                        print(f"[fanta] key report {role}/{part}: excluded={sorted(rep['excluded'])[:20]} merged={rep['merged']}")
        else:
            parity_ratio_by_lang, parity_anchor = parity.compute_lang_parity_ratios(
                self.train_groups, cfg.anchor_lang  # type: ignore[arg-type]
            )
            if parity_anchor != cfg.anchor_lang:
                print(
                    f"[fanta] anchor language {cfg.anchor_lang!r} not present in this corpus; "
                    f"falling back to {parity_anchor!r} for per-language target-rate scaling"
                )
            target_rate_by_lang = {
                lang: max(
                    cfg.target_rate_floor,
                    min(cfg.target_rate_ceiling, cfg.target_rate_anchor * ratio),
                )
                for lang, ratio in parity_ratio_by_lang.items()
            }

        steps_per_epoch = max(
            1, math.ceil(len(self.train_groups) / cfg.per_device_train_batch_size)
        )
        if sd is not None:
            steps_per_epoch = sd.opts.eval_every_steps or max(
                1, math.ceil(len(sd.anchor_groups) / sd.sampler.groups_per_step())
            )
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

        concat_index = _build_concat_index(self.train_groups)
        if cfg.group_concat_size > 1:
            sig_sizes = sorted((len(v) for v in concat_index.values()), reverse=True)
            print(
                f"[fanta] group_concat_size={cfg.group_concat_size}: "
                f"{len(concat_index)} distinct language-set signatures across "
                f"{len(self.train_groups)} groups (largest signatures: {sig_sizes[:5]})"
            )

        # The closure always uses the current model weights.
        eval_induce_fn_by_lang = None
        if self.eval_groups:
            eval_langs = {lang for group in self.eval_groups for lang in group}

            eval_induce_fn_by_lang = induce.induce_fn_by_lang(model, device, eval_langs)

        gold_words_by_lang = None
        if cfg.morphology_gold_dir:
            from common.data.morphology import gold as prepare_morphology_gold

            gold_words_by_lang = prepare_morphology_gold.load_morphology_gold(cfg.morphology_gold_dir)

        gold_split = None
        if sd is not None and gold_words_by_lang:
            # Spec path: evals use held-out words only and only the train part can be a morph target.
            gold_train, gold_held, sd.morph_protocol = fanta_spec.normalize_gold(
                gold_words_by_lang, cfg.morph_holdout_frac, [x for x in cfg.morph_holdout_langs.split(",") if x]
            )
            gold_split = (gold_train, gold_held)
            gold_words_by_lang = gold_held
            print(f"[fanta] morph protocol: {sd.morph_protocol}")

        morph = None
        if cfg.lambda_morph > 0:
            if not gold_words_by_lang:
                raise ValueError("lambda_morph > 0 needs morphology_gold_dir with gold data")
            morph = morph_loss.MorphSupervision(cfg, gold_words_by_lang if gold_split is None else {}, split=gold_split)
            gold_words_by_lang = morph.eval_gold
            if morph.mode != "pseudo":
                self._report_context(morph, sd, cfg)
            elif sd is not None and sd.morph_protocol is not None:
                sd.morph_protocol["morph_mode"] = "pseudo"
            print(
                f"[fanta] morph supervision: lambda_morph={cfg.lambda_morph} train langs={len(morph.langs)} "
                f"held-out langs={len(morph.eval_gold)} (words: {sum(len(w) for w in morph.eval_gold.values())})"
            )

        run = None
        provenance = None
        if sd is not None:
            from common.wandb_utils import tracking

            run = tracking.init_run(
                "fanta",
                {
                    **morph_loss.config_dict(cfg), "spec_options": sd.opts.__dict__, "target_rate_by_lang": target_rate_by_lang,
                    "num_anchor_groups": len(sd.anchor_groups), "num_text_languages": len(sd.text_by_lang),
                    "num_text_docs": sum(map(len, sd.text_by_lang.values())), "fairness_keys": sorted(sd.policy.keys),
                    "excluded_keys": sd.policy.excluded, "unpaired_keys": target_info["unpaired_keys"],
                    "fairness_all_anchor_langs": sd.opts.fairness_all_anchor_langs, "num_fairness_keys": len(sd.policy.keys),
                    "fairness_excluded_no_target": sd.policy.excluded_no_target,
                    "morph_protocol": sd.morph_protocol, "model_parameters": model.num_parameters(),
                    "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                },
                spec=sd.spec, spec_role=fanta_spec.TEXT_ROLE, lineage=sd.lineage_compact(), project=cfg.wandb_project,
                name=cfg.run_name or None, use_wandb=cfg.use_wandb,
            )
            self.run = run
            provenance = sd.provenance(morph_loss.config_dict(cfg), run)
        elif cfg.use_wandb:
            import wandb

            run = wandb.init(  # type: ignore[attr-defined]
                project=cfg.wandb_project,
                name=cfg.run_name or None,
                config={
                    **morph_loss.config_dict(cfg),
                    "target_rate_by_lang": target_rate_by_lang,
                    "num_train_groups": len(self.train_groups),
                    "model_parameters": model.num_parameters(),
                    "num_eval_groups": len(self.eval_groups) if self.eval_groups else 0,
                    "steps_per_epoch": steps_per_epoch,
                    "total_steps": total_steps,
                },
            )

        progress, anomalies, best = wl.Progress(total_steps), wl.Anomalies(), wl.BestTracker()
        token_freq: TokenFreqByLang = defaultdict(Counter)
        loss_trace: list[float] = []
        fairness_loss_trace: list[float] = []
        n_groups = len(self.train_groups)
        num_truncated = 0
        num_sequences_total = 0

        best_metric = float("inf")
        best_state_dict = None
        epochs_without_improvement = 0
        stopped_early = False

        pbar = tqdm(range(total_steps), desc="training", unit="step")
        postfix = {}
        last_dev_eval: dict = {}
        last_morph_heldout: dict = {}
        is_anchor_row: list[bool] = []  # spec path only
        for step in pbar:
            batch_size = min(cfg.per_device_train_batch_size, n_groups)
            batch_items = []
            orig_texts: list = []
            trunc_flags: list[bool] = []
            if sd is not None:
                batch = sd.sampler.sample(step, total_steps)
                is_anchor_row = [a for _, _, a in batch.rows]
                for lang, text, _a in batch.rows:
                    orig_texts.append(text)
                    text, was_truncated = bytes_utils.truncate_to_max_bytes(text, cfg.max_seq_length)
                    trunc_flags.append(was_truncated)
                    num_sequences_total += 1
                    num_truncated += int(was_truncated)
                    batch_items.append((lang, bytes_utils.bytes_to_tensor(text, device)))
                batch_groups = []
            else:
                group_idx = rng.choice(n_groups, size=batch_size, replace=False)
                batch_groups = [self.train_groups[i] for i in group_idx]
            for group in batch_groups:
                langs_in_group = list(group.keys())
                if cfg.group_sample_size and len(langs_in_group) > cfg.group_sample_size:
                    langs_in_group = list(
                        rng.choice(langs_in_group, size=cfg.group_sample_size, replace=False)
                    )

                # The same rows are used for every language of a group, which keeps them comparable.
                if cfg.group_concat_size > 1:
                    candidates = concat_index[frozenset(group.keys())]
                    k = min(cfg.group_concat_size, len(candidates))
                    concat_idx = rng.choice(candidates, size=k, replace=False)
                    concat_groups = [self.train_groups[i] for i in concat_idx]
                else:
                    concat_groups = [group]

                for lang in langs_in_group:
                    text = _concat_texts([g[lang] for g in concat_groups])
                    orig_texts.append(text)
                    text, was_truncated = bytes_utils.truncate_to_max_bytes(text, cfg.max_seq_length)
                    trunc_flags.append(was_truncated)
                    num_sequences_total += 1
                    if was_truncated:
                        num_truncated += 1
                    batch_items.append((lang, bytes_utils.bytes_to_tensor(text, device)))

            langs = [lang for lang, _ in batch_items]
            tensors = [seq for _, seq in batch_items]
            padded, lengths = trainer_utils.pad_batch(tensors, device)

            optimizer.zero_grad()
            output = model(padded, lengths)
            ce_loss, num_valid, num_correct = fanta_model.next_byte_loss(padded, lengths, output.logits)
            if sd is not None:
                gini_loss, anchor_loss, per_lang_rate = fanta_spec.fairness_terms(
                    langs, is_anchor_row, lengths, output, sd.policy.keys, target_rate_by_lang, rate_on_text=sd.opts.rate_anchor_on_text
                )
                rate_anchor_rows, rate_text_rows = fanta_spec.domain_mean_rates(is_anchor_row, lengths, output)
            else:
                gini_loss, per_lang_rate = fanta_model.fairness_loss(langs, lengths, output)
                anchor_loss = fanta_model.rate_anchor_loss(per_lang_rate, target_rate_by_lang)
            loss = ce_loss + cfg.lambda_fair * gini_loss + cfg.lambda_rate * anchor_loss
            morph_value = None
            morph_info = None
            if morph is not None and morph.mode != "pseudo":
                rows_ctx = [(l, o, t.shape[0], f) for l, o, t, f in zip(langs, orig_texts, tensors, trunc_flags)]
                morph_term, morph_info = morph.step_loss(step, model, device, output, rows_ctx)
                loss = loss + cfg.lambda_morph * morph_term
                morph_value = morph_term.item()
            elif morph is not None and morph.active(step):
                morph_term = morph.loss(model, device)
                loss = loss + cfg.lambda_morph * morph_term
                morph_value = morph_term.item()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()

            boundaries = induction.boundaries_from_assignment(output.assignment.detach(), lengths)
            for (lang, _), seq, actions in zip(batch_items, tensors, boundaries):
                token_freq[lang].update(bytes_utils.spans_from_boundaries(seq, actions))

            loss_value = loss.item()
            gini_value = gini_loss.item()
            anchor_value = anchor_loss.item()
            loss_trace.append(loss_value)
            fairness_loss_trace.append(gini_value)
            byte_accuracy = num_correct / num_valid if num_valid else 0.0

            postfix["loss"] = f"{loss_value:.3f}"
            postfix["ce"] = f"{ce_loss.item():.3f}"
            postfix["gini"] = f"{gini_value:.4f}"
            postfix["anchor"] = f"{anchor_value:.4f}"
            postfix["acc"] = f"{byte_accuracy:.3f}"
            if morph_value is not None:
                postfix["morph"] = f"{morph_value:.4f}"
            pbar.set_postfix(postfix)

            if (
                cfg.output_dir
                and cfg.save_steps
                and step > 0
                and step % cfg.save_steps == 0
            ):
                self._save(cfg, model, provenance)

            if run is not None:
                run.log(
                    {
                        "train/loss": loss_value,
                        "train/ce_loss": ce_loss.item(),
                        "train/fairness_loss_gini": gini_value,
                        "train/rate_anchor_loss": anchor_value,
                        "train/byte_accuracy": byte_accuracy,
                        "train/mean_compression_rate": float(
                            np.mean([v.item() for v in per_lang_rate.values()]) if per_lang_rate else 0.0
                        ),
                        "train/num_langs_this_step": len(per_lang_rate),
                        **({"train/rate_anchor_rows": rate_anchor_rows, "train/rate_text_rows": rate_text_rows} if sd is not None else {}),
                        "train/learning_rate": scheduler.get_last_lr()[0],
                        "train/num_truncated_total": num_truncated,
                        "train/step": step, "train/grad_norm": float(grad_norm),
                        **anomalies.update(loss_value), **progress.update(step + 1, tokens=sum(len(t) for t in tensors)),
                    },
                    step=step,
                )
                if not math.isfinite(loss_value):
                    wl.alert(run, "FANTA NaN loss", f"step {step}: loss={loss_value}")
                if morph_value is not None:
                    run.log({"train/morph_loss": morph_value}, step=step)
                if morph_info is not None:
                    ctx = {
                        "train/morph_loss_context": morph_info["context"], "train/morph_context_words": morph_info["words"],
                        "train/morph_context_coverage": morph_info["words"] / morph_info["detected"] if morph_info["detected"] else 0.0,
                        "train/morph_context_langs": morph_info["langs"],
                    }
                    if morph_info["pseudo"] is not None:
                        ctx["train/morph_loss_pseudo"] = morph_info["pseudo"]
                    run.log(ctx, step=step)
                if sd is not None:
                    run.log(
                        {
                            "train/anchor_sequences": batch.n_anchor, "train/text_sequences": batch.n_text,
                            "train/anchor_fraction_target": batch.anchor_fraction,
                            "train/num_langs_in_fairness": len(per_lang_rate),
                        },
                        step=step,
                    )
                    if batch.part_rows:
                        run.log({f"train/anchor_share/{k}": v / max(1, batch.n_anchor) for k, v in batch.part_rows.items()}, step=step)

            if step % cfg.log_steps == 0:
                avg_span_len = reporting.avg_span_length(token_freq)
                collapse_warn = ""
                if avg_span_len and avg_span_len < 1.2:
                    collapse_warn = " <-- CHECK: drifting toward single-byte spans"
                elif avg_span_len > 40:
                    collapse_warn = " <-- CHECK: drifting toward whole-sequence spans"
                truncated_note = (
                    f" truncated_total={num_truncated}" if cfg.max_seq_length else ""
                )
                pbar.write(
                    f"[step {step:4d}] loss={loss_value:.4f} ce={ce_loss.item():.4f} "
                    f"gini={gini_value:.4f} anchor={anchor_value:.4f} acc={byte_accuracy:.3f} "
                    f"avg_span={avg_span_len:.2f} langs_this_step={len(per_lang_rate)}"
                    f"{truncated_note}{collapse_warn}"
                    + (f" anchor_seqs={batch.n_anchor} text_seqs={batch.n_text} f={batch.anchor_fraction:.2f}" if sd is not None else "")
                    + (f" morph={morph_value:.4f}" if morph_value is not None else "")
                )
                if run is not None:
                    rates = {lang: v.item() for lang, v in per_lang_rate.items()}
                    run.log(
                        {
                            **{f"fairness/rate/{lang}": v for lang, v in rates.items()},
                            **wl.distribution(rates, "fairness/rate_dist"), **wl.gpu_memory(), "train/avg_span_length": avg_span_len,
                        },
                        step=step,
                    )

            if eval_induce_fn_by_lang and step % steps_per_epoch == 0:
                objective = None  # set only when morphology is scored; otherwise early stopping uses token_parity_spread
                eval_sample = cross_tokenizer.sample_eval_groups(
                    self.eval_groups, cfg.max_eval_samples, seed=cfg.seed  # type: ignore[arg-type]
                )
                eval_results = cross_tokenizer.evaluate_on_groups(eval_induce_fn_by_lang, eval_sample, vocab_size=cfg.vocab_size, **({"anchor_lang": cfg.anchor_lang} if sd is not None else {}))  # type: ignore[arg-type]
                cross_tokenizer.report_eval(eval_results, label=f"fanta step {step} dev")
                last_dev_eval = {
                    "step": step, "n_groups": len(eval_sample),
                    **{k: eval_results[k] for k in ("avg_compression", "gini", "token_parity_spread") if k in eval_results},
                }
                mean_fertility = (
                    sum(eval_results["fertility"].values()) / len(eval_results["fertility"])
                    if eval_results["fertility"] else 0.0
                )
                if run is not None:
                    log_dict = cross_tokenizer.eval_wandb_log_dict(eval_results)
                    log_dict["eval/fertility_mean"] = mean_fertility
                    log_dict.update(wl.distribution(eval_results["per_lang_compression"], "eval/compression_dist"))
                    log_dict.update(best.update({"gini": eval_results["gini"], "token_parity_spread": eval_results["token_parity_spread"]}) if "token_parity_spread" in eval_results else {})
                    run.log(log_dict, step=step)
                    wl.per_language_table(run, "tables/per_language_dev", {
                        lang: {"compression": eval_results["per_lang_compression"].get(lang), "fertility": eval_results["fertility"].get(lang),
                               "renyi": eval_results["renyi"].get(lang), "rate_train_step": per_lang_rate[lang].item() if lang in per_lang_rate else None}
                        for lang in eval_results["per_lang_compression"]}, step)
                    wl.log_table(run, "tables/probe_segmentation", wl.PROBE_COLUMNS,
                                 wl.probe_rows(lambda raw: induction.induce_spans(model, raw, device), step=step), step)

                if gold_words_by_lang:
                    from common.eval import morphology
                    from common.eval import tuning_objective as tuning_objective_module

                    med_by_lang = morphology.mean_med_by_lang(
                        eval_induce_fn_by_lang, gold_words_by_lang,  # type: ignore[arg-type]
                        max_words_per_lang=cfg.max_morphology_words, seed=cfg.seed,
                    )
                    if med_by_lang:
                        mean_med = sum(m["med"] for m in med_by_lang.values()) / len(med_by_lang)
                        objective = tuning_objective_module.tuning_objective(
                            eval_results["token_parity_spread"], eval_results["avg_compression"], mean_med,
                            eval_results["gini"],
                        )
                        pbar.write(
                            f"  morphology: mean_med={mean_med:.3f} "
                            f"({len(med_by_lang)} language(s), <= {cfg.max_morphology_words} words each) "
                            f"tuning_objective={objective:.3f}"
                        )
                        if run is not None:
                            med_log_dict = {f"eval/med/{lang}": m["med"] for lang, m in med_by_lang.items()}
                            med_log_dict["eval/med_mean"] = mean_med
                            med_log_dict["eval/tuning_objective"] = objective
                            last_dev_eval.update({"mean_med": mean_med, "tuning_objective": objective})
                            run.log(med_log_dict, step=step)

                if morph is not None:
                    res = morph.heldout_eval(model, device)
                    held = morph_loss.mean_metrics(res)
                    last_morph_heldout = {"per_language": res, "mean": held, "step": step}
                    if sd is not None and sd.morph_protocol:  # label language-level vs word-level holdout
                        last_morph_heldout["holdout"] = {k: sd.morph_protocol[k] for k in ("mode", "holdout_langs", "heldout_digest")}
                    if held:
                        pbar.write(
                            f"  morph held-out: med={held['med']:.3f} consistency_f1={held['consistency_f1']:.3f} "
                            f"({len(res)} language(s))"
                        )
                        if run is not None:
                            held_log = {f"eval/morph_heldout/med/{k}": r["med"] for k, r in res.items()}
                            held_log.update({f"eval/morph_heldout/consistency_f1/{k}": r["consistency_f1"] for k, r in res.items()})
                            held_log["eval/morph_heldout/med_mean"] = held["med"]
                            held_log["eval/morph_heldout/consistency_f1_mean"] = held["consistency_f1"]
                            run.log(held_log, step=step)

                if cfg.early_stopping_patience > 0:
                    current_metric = objective if objective is not None else eval_results["token_parity_spread"]
                    if current_metric < best_metric - cfg.early_stopping_min_delta:
                        best_metric = current_metric
                        best_state_dict = copy.deepcopy(model.state_dict())
                        epochs_without_improvement = 0
                    else:
                        epochs_without_improvement += 1
                        pbar.write(
                            f"  early stopping: {epochs_without_improvement}/{cfg.early_stopping_patience} "
                            f"epoch(s) without improvement (current={current_metric:.4f} best={best_metric:.4f})"
                        )
                    if run is not None:
                        run.log(
                            {"eval/early_stopping_metric": current_metric, "eval/early_stopping_best": best_metric},
                            step=step,
                        )
                    if epochs_without_improvement >= cfg.early_stopping_patience:
                        pbar.write(
                            f"[fanta] early stopping at step {step}: no improvement in "
                            f"{cfg.early_stopping_patience} consecutive dev evals"
                        )
                        stopped_early = True
                        break

        if cfg.max_seq_length:
            pct = 100 * num_truncated / num_sequences_total if num_sequences_total else 0.0
            print(
                f"[fanta] max_seq_length={cfg.max_seq_length}: truncated "
                f"{num_truncated}/{num_sequences_total} sequences ({pct:.2f}%) over the full run"
            )

        # Restore the best weights whenever tracking was active, not only after an early stop.
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            print(
                f"[fanta] early stopping active: restored best-seen weights "
                f"(metric={best_metric:.4f}{', stopped early' if stopped_early else ', ran full total_steps'})"
            )

        final_vocab = vocab.top_k_by_frequency(token_freq, cfg.vocab_size)
        if cfg.output_dir:
            self._save(cfg, model, provenance)
            print(f"saved model checkpoint to {cfg.output_dir}")

        self.token_freq = token_freq
        self.vocab = final_vocab  # type: ignore[assignment]
        self.loss_trace = loss_trace
        self.fairness_loss_trace = fairness_loss_trace

        if sd is not None:
            self.summary = {
                "steps_run": len(loss_trace), "total_steps": total_steps, "stopped_early": stopped_early,
                "best_early_stopping_metric": best_metric if best_state_dict is not None else None,
                "loss_tail_mean": float(np.mean(loss_trace[-10:])) if loss_trace else None,
                "last_tuning_dev_eval": last_dev_eval, "morph_heldout_final": last_morph_heldout or None,
                "num_truncated": num_truncated, "num_sequences": num_sequences_total,
                "fairness": sd.key_report(), "morph_protocol": sd.morph_protocol,
                "unpaired_keys": target_info["unpaired_keys"], "anchor_used": target_info["anchor_used"],
            }
        if run is not None:
            avg_span_len, final_vocab_size = reporting.collapse_stats(token_freq, final_vocab)
            run.log(
                {
                    "final/vocab_size": final_vocab_size,
                    "final/avg_span_length_bytes": avg_span_len,
                    "final/char_collapse": int(avg_span_len < 1.2),
                    "final/sentence_collapse": int(avg_span_len > 40),
                    "final/stopped_early": int(stopped_early),
                    "final/best_early_stopping_metric": best_metric if best_state_dict is not None else None,
                }
            )
            wl.log_tokenizer_train(run, token_freq, final_vocab)
            held_mean = (last_morph_heldout or {}).get("mean") or {}
            wl.set_final(run, {
                "vocab_size": final_vocab_size, "avg_span_length_bytes": avg_span_len, "loss_tail": float(np.mean(loss_trace[-10:])) if loss_trace else None,
                "gini": last_dev_eval.get("gini"), "compression": last_dev_eval.get("avg_compression"),
                "token_parity_spread": last_dev_eval.get("token_parity_spread"), "med_heldout": held_mean.get("med"),
                "f1_heldout": held_mean.get("consistency_f1"), "steps_run": len(loss_trace), "nan_steps": anomalies.nan, "loss_spikes": anomalies.spikes,
            })
            run.finish()
        return model, token_freq, final_vocab, loss_trace, fairness_loss_trace


def _report_quick_test_metrics(
    token_freq: TokenFreqByLang, final_vocab: set[bytes], loss_trace: list[float], fairness_loss_trace: list[float]
) -> dict[str, float]:
    """Runs the induced vocabulary of the quick test through the shared metrics and reports."""
    reporting.report_collapse(token_freq, final_vocab)

    loss_head, loss_tail = quick_test.head_tail_mean(loss_trace)
    print(
        f"\nloss: first-5-step avg={loss_head:.4f}  last-5-step avg={loss_tail:.4f}"
    )
    gini_head, gini_tail = quick_test.head_tail_mean(fairness_loss_trace)
    print(
        f"fairness (gini) loss: first-5-step avg={gini_head:.4f}  last-5-step avg={gini_tail:.4f}"
    )

    quick_test.print_per_language_metrics(token_freq, "per-language metrics on the induced (discretized) vocabulary")

    return {"loss_head": loss_head, "loss_tail": loss_tail, "gini_head": gini_head, "gini_tail": gini_tail}


def run_quick_test() -> tuple[fanta_model.MantaModel, TokenFreqByLang, set[bytes]]:
    """Quick test: runs end to end and the CE loss decreases."""
    import json
    import os
    import tempfile

    args = FantaConfig(
        max_steps=80, per_device_train_batch_size=8, group_sample_size=8, vocab_size=384, log_steps=10,
        max_morphology_words=5,
    )
    train_groups = synthetic.make_synthetic_parallel_groups(200, seed=args.seed)
    eval_groups = synthetic.make_synthetic_parallel_groups(20, seed=args.seed + 1)

    with tempfile.TemporaryDirectory() as gold_dir:
        with open(os.path.join(gold_dir, "high_resource.jsonl"), "w", encoding="utf-8") as f:
            for word, morphs in [("aabbcc", ["aa", "bb", "cc"]), ("ddee", ["dd", "ee"])]:
                f.write(json.dumps({"word": word, "morphs": morphs, "source": "synthetic"}) + "\n")
        args.morphology_gold_dir = gold_dir

        trainer = FantaTrainer(args, train_groups, eval_groups=eval_groups)  # type: ignore[arg-type]
        model, token_freq, final_vocab, loss_trace, fairness_loss_trace = trainer.train()

    metrics = _report_quick_test_metrics(token_freq, final_vocab, loss_trace, fairness_loss_trace)

    assert loss_trace, "no steps recorded at all"
    assert metrics["loss_tail"] < metrics["loss_head"], (
        f"CE loss did not decrease: first-5 avg={metrics['loss_head']:.4f}, "
        f"last-5 avg={metrics['loss_tail']:.4f}"
    )
    print("\nFANTA quick test passed.")
    return model, token_freq, final_vocab


if __name__ == "__main__":
    run_quick_test()
