"""Wraps TransformerLM and TokenizerAdapter as an lm_eval LM so lm-evaluation-harness tasks run on any tokenizer system."""

from typing import Any

import torch
import torch.nn.functional as F
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import handle_stop_sequences, normalize_gen_kwargs
from tqdm.auto import tqdm

from systems.pretraining.common import sequences
from systems.pretraining import model as lm_model
from systems.pretraining import tokenizer_adapter

# task_name prefixes that carry a language hint
def _encode_tensor(
    adapter: tokenizer_adapter.TokenizerAdapter, text: str, lang: str | None, device: str
) -> tuple[list[int], torch.Tensor]:
    ids = adapter.encode(text, lang=lang)
    return ids, torch.tensor([ids], dtype=torch.long, device=device)


def _loglikelihood_full(
    model: lm_model.TransformerLM,
    adapter: tokenizer_adapter.TokenizerAdapter,
    context: str,
    continuation: str,
    lang: str | None = None,
    device: str = "cpu",
) -> tuple[float, int, bool]:
    """Return (sum_logprob, num_tokens, is_greedy) of a continuation, encoded jointly with its context."""
    context_ids, _ = _encode_tensor(adapter, context, lang, device)
    full_ids, _ = _encode_tensor(adapter, context + continuation, lang, device)
    split = sequences.common_prefix_len(context_ids, full_ids)

    if split == 0:
        # No BOS is trained; eos_id separates documents, so it starts the sequence.
        full_ids = [adapter.eos_id] + full_ids
        split = 1

    if split >= len(full_ids) - 1:
        raise ValueError(
            f"continuation {continuation!r} tokenized to nothing new past the "
            f"context boundary (split={split}, len(full_ids)={len(full_ids)}); "
            "cannot score an empty continuation"
        )

    max_seq_len = model.cfg.max_seq_len
    if len(full_ids) > max_seq_len:
        # Truncate the context from the left, keeping the continuation intact.
        drop = len(full_ids) - max_seq_len
        if drop >= split:
            raise ValueError(
                f"continuation {continuation!r} alone (+ boundary tokens) needs "
                f"{len(full_ids) - split} tokens, which doesn't fit in this "
                f"model's max_seq_len={max_seq_len}"
            )
        full_ids = full_ids[drop:]
        split -= drop

    ids_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(ids_tensor)
    scored_logits = logits[0, split - 1 : -1].float()
    logprobs = F.log_softmax(scored_logits, dim=-1)
    target = ids_tensor[0, split:]
    token_logprobs = logprobs.gather(1, target.unsqueeze(1)).squeeze(1)
    is_greedy = bool((scored_logits.argmax(dim=-1) == target).all().item())
    return token_logprobs.sum().item(), target.numel(), is_greedy


# Finite stand-in for a request that cannot be scored (fanta/manta boundary drift).
_DEGENERATE_LOGPROB = -100.0

# Floor so that lambada's exp()-based perplexity cannot overflow.
_MIN_LOGPROB = -700.0


_LANG_PREFIXES = (
    "xnli_",
    "xcopa_",
    "xstorycloze_",
    "lambada_openai_mt_",
    "global_piqa_nonparallel_cloze_",
    "global_piqa_parallel_cloze_",
)


def _lang_from_task_name(task_name: str | None) -> str | None:
    if not task_name:
        return None
    for prefix in _LANG_PREFIXES:
        if task_name.startswith(prefix):
            return task_name[len(prefix) :]
    return None


@register_model("thesis_lm")
class ThesisLM(LM):
    """lm_eval model for one checkpoint and tokenizer system, configured like cli_lm_eval.py's flags."""

    def __init__(
        self,
        model: lm_model.TransformerLM | None = None,
        adapter: tokenizer_adapter.TokenizerAdapter | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        if model is None or adapter is None:
            raise ValueError(
                "ThesisLM needs both model and adapter; use ThesisLM.from_pretrained(...) "
                "or create_from_arg_string(...), not the plain constructor directly"
            )
        self.model = model
        self.adapter = adapter
        self._device = device
        self._rank = 0
        self._world_size = 1

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str,
        system: str,
        tokenizer_checkpoint: str,
        vocab_json: str | None = None,
        device: str = "cpu",
        hash_buckets: int = 0,
    ) -> "ThesisLM":
        """Build from a checkpoint; hash_buckets must match what data_prep.py used."""
        from systems.pretraining import checkpoint_io

        model = checkpoint_io.load_pretrained_model(checkpoint, device=device)
        adapter = tokenizer_adapter.TokenizerAdapter.load(
            system, tokenizer_checkpoint, vocab_json_path=vocab_json, device=device,
            num_hash_buckets=hash_buckets,
        )
        return cls(model=model, adapter=adapter, device=device)

    @classmethod
    def create_from_arg_string(cls, arg_string: str, additional_config: dict[str, Any] | None = None) -> "ThesisLM":
        """Support lm-eval's own `--model thesis_lm --model_args k=v,k=v` CLI."""
        kwargs: dict[str, Any] = {}
        for pair in arg_string.split(","):
            pair = pair.strip()
            if not pair:
                continue
            key, _, value = pair.partition("=")
            kwargs[key] = value
        kwargs.update(additional_config or {})
        return cls.from_pretrained(**kwargs)

    def loglikelihood(self, requests: list[Instance], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        """Return (logprob, is_greedy) per (context, continuation) request, flooring degenerate ones."""
        results = []
        for req in tqdm(requests, disable=disable_tqdm, desc="loglikelihood"):
            context, continuation = req.args
            lang = _lang_from_task_name(req.task_name)
            try:
                total_lp, _, is_greedy = _loglikelihood_full(
                    self.model, self.adapter, context, continuation, lang, self._device
                )
            except ValueError as e:
                print(f"ThesisLM.loglikelihood: scoring {continuation!r} as degenerate instead of raising ({e})")
                total_lp, is_greedy = _DEGENERATE_LOGPROB, False
            results.append((max(total_lp, _MIN_LOGPROB), is_greedy))
        return results

    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> list[float]:
        """Return the unconditional log-likelihood of each (text,) request, without chunking long texts."""
        results = []
        for req in tqdm(requests, disable=disable_tqdm, desc="loglikelihood_rolling"):
            (text,) = req.args
            try:
                total_lp, _, _ = _loglikelihood_full(self.model, self.adapter, "", text, None, self._device)
            except ValueError as e:
                print(f"ThesisLM.loglikelihood_rolling: scoring {text!r} as degenerate instead of raising ({e})")
                total_lp = _DEGENERATE_LOGPROB
            results.append(max(total_lp, _MIN_LOGPROB))
        return results

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        """Generate for each (context, gen_kwargs) request, truncating the decoded text at `until` strings."""
        results = []
        for req in tqdm(requests, disable=disable_tqdm, desc="generate_until"):
            context, raw_gen_kwargs = req.args
            gen_kwargs = normalize_gen_kwargs(raw_gen_kwargs or {}, default_max_gen_toks=128)
            until = handle_stop_sequences(gen_kwargs.get("until"), eos=None)
            max_gen_toks = gen_kwargs["max_gen_toks"]
            do_sample = gen_kwargs.get("do_sample", False)
            temperature = gen_kwargs.get("temperature", 1.0) if do_sample else 1.0
            top_k = None if do_sample else 1

            lang = _lang_from_task_name(req.task_name)
            ids, ids_tensor = _encode_tensor(self.adapter, context, lang, self._device)
            generated = self.model.generate(
                ids_tensor, max_new_tokens=max_gen_toks, temperature=temperature, top_k=top_k
            )
            new_ids = generated[0, len(ids) :].tolist()
            text = self.adapter.decode(new_ids).decode("utf-8", errors="replace")

            cut = len(text)
            for stop in until:
                idx = text.find(stop)
                if idx != -1:
                    cut = min(cut, idx)
            results.append(text[:cut])
        return results
