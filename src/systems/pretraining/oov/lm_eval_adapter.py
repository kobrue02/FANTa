"""lm-evaluation-harness adapter for FantaWithByteDecoderModel, without generation support."""

from typing import Any

import torch
from lm_eval.api.instance import Instance
from lm_eval.api.registry import register_model
from tqdm.auto import tqdm

from systems.pretraining import lm_eval_adapter as base
from systems.pretraining.common import sequences
from systems.pretraining import shard_dataset, tokenizer_adapter
from systems.pretraining.oov import train as oov_train

Key = tuple[int, bytes]


def token_keys(ids: list[int], oov_spans: list[bytes], oov_id: int) -> list[Key]:
    """Return (id, span bytes) per token, so OOV tokens are equal only if their bytes are."""
    spans = iter(oov_spans)
    return [(i, next(spans) if i == oov_id else b"") for i in ids]


def pack_spans(ids: list[int], oov_spans: list[bytes], oov_id: int, cap: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack spans into the model's (span_bytes, span_lens, oov_idx) input format."""
    k = max(len(oov_spans), 1)
    span_bytes = torch.zeros(1, k, cap, dtype=torch.uint8)
    span_lens = torch.zeros(1, k, dtype=torch.int64)
    for r, piece in enumerate(oov_spans):
        if len(piece) > cap:
            raise ValueError(f"OOV span of {len(piece)} bytes exceeds the cap {cap}")
        span_bytes[0, r, : len(piece)] = torch.tensor(list(piece), dtype=torch.uint8)
        span_lens[0, r] = len(piece)
    oov_idx, row = [], 0
    for i in ids:
        if i == oov_id:
            oov_idx.append(row)
            row += 1
        else:
            oov_idx.append(-1)
    return span_bytes, span_lens, torch.tensor([oov_idx], dtype=torch.int64)


@torch.no_grad()
def loglikelihood_full(
    model: torch.nn.Module, adapter: Any, context: str, continuation: str, lang: str | None, device: str,
    oov_id: int, cap: int,
) -> tuple[float, int, bool]:
    """Return (logprob, num_tokens, is_greedy) of a continuation, where is_greedy checks only the main head."""
    (ids_c, oov_c), (ids_f, oov_f) = adapter.encode_batch_with_oov([context, context + continuation], [lang, lang])
    split = sequences.common_prefix_len(token_keys(ids_c, oov_c, oov_id), token_keys(ids_f, oov_f, oov_id))
    if split == 0:
        ids_f, split = [adapter.eos_id] + ids_f, 1
    if split >= len(ids_f) - 1:
        raise ValueError(
            f"continuation {continuation!r} tokenized to nothing new past the context boundary "
            f"(split={split}, len(ids)={len(ids_f)}); cannot score an empty continuation"
        )
    max_seq_len = model.cfg.max_seq_len
    if len(ids_f) > max_seq_len:
        drop = len(ids_f) - max_seq_len
        if drop >= split:
            raise ValueError(f"continuation {continuation!r} alone needs {len(ids_f) - split} tokens, more than max_seq_len={max_seq_len}")
        oov_f = oov_f[sum(1 for i in ids_f[:drop] if i == oov_id) :]
        ids_f, split = ids_f[drop:], split - drop

    span_bytes, span_lens, oov_idx = pack_spans(ids_f, oov_f, oov_id, cap)
    x = torch.tensor([ids_f[:-1]], dtype=torch.long)
    y = torch.tensor([ids_f[1:]], dtype=torch.long)
    y[0, : split - 1] = -100
    x, y, span_bytes, span_lens, oov_idx = (t.to(device) for t in (x, y, span_bytes, span_lens, oov_idx))
    out = model(x, y, span_bytes, span_lens, oov_idx)
    valid = y != -100
    n_scored = int(valid.sum())
    total_nll = float(out.token_loss) * n_scored + float(out.oov_byte_nll)
    pred = model.lm.lm_head(out.hidden).argmax(dim=-1)
    return -total_nll, n_scored, bool((pred[valid] == y[valid]).all().item())


@register_model("thesis_lm_oov")
class OovThesisLM(base.ThesisLM):
    """ThesisLM for a byte-decoder checkpoint, needing the shard dir it was trained on."""

    def __init__(self, model: Any = None, adapter: Any = None, device: str = "cpu", oov_id: int = 0, cap: int = 0) -> None:
        super().__init__(model=model, adapter=adapter, device=device)
        self.oov_id, self.cap = oov_id, cap

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls, checkpoint: str, shard_dir: str, tokenizer_checkpoint: str, vocab_json: str, system: str = "fanta",
        device: str = "cpu",
    ) -> "OovThesisLM":
        meta = shard_dataset.load_shard_meta(shard_dir)
        if not meta.get("oov_bytes_cap"):
            raise ValueError(f"{shard_dir} was not prepped with --oov-bytes-cap")
        model = oov_train.load_oov_model(checkpoint, shard_dir, device)
        adapter = tokenizer_adapter.TokenizerAdapter.load(
            system, tokenizer_checkpoint, vocab_json_path=vocab_json, device=device, num_hash_buckets=1,
            oov_bytes_cap=int(meta["oov_bytes_cap"]),
        )
        return cls(model=model, adapter=adapter, device=device, oov_id=int(meta["oov_id"]), cap=int(meta["oov_bytes_cap"]))

    def _score(self, context: str, continuation: str, lang: str | None) -> tuple[float, bool]:
        total_lp, _, greedy = loglikelihood_full(
            self.model, self.adapter, context, continuation, lang, self._device, self.oov_id, self.cap
        )
        return max(total_lp, base._MIN_LOGPROB), greedy

    def loglikelihood(self, requests: list[Instance], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        results = []
        for req in tqdm(requests, disable=disable_tqdm, desc="loglikelihood"):
            context, continuation = req.args
            lang = base._lang_from_task_name(req.task_name)
            try:
                results.append(self._score(context, continuation, lang))
            except ValueError as e:
                print(f"OovThesisLM.loglikelihood: scoring {continuation!r} as degenerate instead of raising ({e})")
                results.append((base._DEGENERATE_LOGPROB, False))
        return results

    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> list[float]:
        results = []
        for req in tqdm(requests, disable=disable_tqdm, desc="loglikelihood_rolling"):
            (text,) = req.args
            try:
                results.append(self._score("", text, None)[0])
            except ValueError as e:
                print(f"OovThesisLM.loglikelihood_rolling: scoring {text!r} as degenerate instead of raising ({e})")
                results.append(base._DEGENERATE_LOGPROB)
        return results

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        raise NotImplementedError("OovThesisLM scores log-likelihoods only; generation through the byte decoder is not wired up")
