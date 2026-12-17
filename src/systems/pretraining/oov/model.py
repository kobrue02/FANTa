"""TransformerLM with a byte encoder and decoder for out-of-vocabulary (OOV) spans."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from systems.pretraining import model as lm_model
from systems.pretraining import model_configs
from systems.pretraining.common import ops
from systems.pretraining.oov import helpers

EOS_BYTE = 256  # decoder output symbol after a span's last byte; bytes are 0..255


@dataclass
class ByteDecoderConfig:
    span_cap: int = 64  # must match the shards' oov_bytes_cap
    encoder_dim: int = 256
    encoder_layers: int = 2
    encoder_heads: int = 4
    decoder_dim: int = 512
    decoder_layers: int = 4
    decoder_heads: int = 8
    oov_weight: float = 1.0  # weight of the byte NLL in the total loss
    chunk_spans: int = 4096  # most spans per encoder/decoder call
    chunk_positions: int = 16384  # most padded byte positions (rows x longest span) per call


class ByteSpanEncoder(nn.Module):
    """Encode a span's bytes into one vector, unaffected by trailing padding."""

    def __init__(self, bd: ByteDecoderConfig, out_dim: int) -> None:
        super().__init__()
        self.chunk, self.chunk_positions = bd.chunk_spans, bd.chunk_positions
        cfg = helpers.block_config(bd.encoder_dim, bd.encoder_layers, bd.encoder_heads, bd.span_cap + 1)
        self.embed = nn.Embedding(256, bd.encoder_dim)
        self.blocks = nn.ModuleList(lm_model.TransformerBlock(cfg) for _ in range(bd.encoder_layers))
        self.norm = lm_model.RMSNorm(bd.encoder_dim)
        self.proj = nn.Linear(bd.encoder_dim, out_dim, bias=False)

    def _encode(self, rows: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        x = self.embed(rows)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        mask = (torch.arange(rows.size(1), device=rows.device)[None, :] < lens[:, None]).unsqueeze(-1)
        pooled = (x * mask).sum(1) / lens.clamp_min(1).unsqueeze(-1).to(x.dtype)
        return self.proj(pooled)

    def forward(self, rows: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        """Encode (n, L) byte rows with lengths (n,) into (n, out_dim), in input order."""
        if rows.numel() == 0:
            return self.proj.weight.new_zeros(0, self.proj.out_features)
        lens = lens.long()
        order, chunks = helpers.length_chunks(lens, self.chunk, self.chunk_positions)
        parts = [self._encode(rows[idx, :L].long(), lens[idx]) for idx, L in chunks]
        return torch.cat(parts)[torch.argsort(order)]


class ByteSpanDecoder(nn.Module):
    """Predict a span's bytes and EOS_BYTE autoregressively, conditioned on a hidden state of the main model."""

    def __init__(self, bd: ByteDecoderConfig, cond_dim: int) -> None:
        super().__init__()
        self.chunk, self.chunk_positions = bd.chunk_spans, bd.chunk_positions
        cfg = helpers.block_config(bd.decoder_dim, bd.decoder_layers, bd.decoder_heads, bd.span_cap + 2)
        self.cond = nn.Linear(cond_dim, bd.decoder_dim, bias=False)
        self.embed = nn.Embedding(256, bd.decoder_dim)
        self.blocks = nn.ModuleList(lm_model.TransformerBlock(cfg) for _ in range(bd.decoder_layers))
        self.norm = lm_model.RMSNorm(bd.decoder_dim)
        self.head = nn.Linear(bd.decoder_dim, 257, bias=False)

    def logits(self, cond: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Return (n, L+1, 257) logits for conditions (n, cond_dim) and teacher-forced bytes (n, L)."""
        x = torch.cat([self.cond(cond).unsqueeze(1), self.embed(rows)], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def nll(self, cond: torch.Tensor, rows: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return the summed NLL over all span bytes plus EOS, and the number of predicted symbols."""
        n = rows.size(0)
        lens = lens.long()
        if n == 0:
            return cond.new_zeros(()), 0
        total, count = cond.new_zeros(()), 0
        _, chunks = helpers.length_chunks(lens, self.chunk, self.chunk_positions)
        for idx, L in chunks:
            r, ln = rows[idx, :L].long(), lens[idx]
            targets = torch.cat([r, r.new_zeros(r.size(0), 1)], dim=1)
            targets[torch.arange(len(ln), device=r.device), ln] = EOS_BYTE
            valid = torch.arange(L + 1, device=r.device)[None, :] <= ln[:, None]
            logits = self.logits(cond[idx], r).float()
            ce = F.cross_entropy(logits.reshape(-1, 257), targets.reshape(-1), reduction="none").view_as(targets)
            total = total + (ce * valid).sum()
            count += int(valid.sum())
        return total, count


@dataclass
class ByteDecoderOutput:
    """Model output, where loss is (token NLL + oov_weight * byte NLL) / tokens."""

    loss: torch.Tensor | None
    token_loss: torch.Tensor | None
    oov_byte_nll: torch.Tensor | None
    oov_byte_count: int
    num_oov_targets: int
    logits: torch.Tensor | None
    hidden: torch.Tensor


class FantaWithByteDecoderModel(nn.Module):
    """TransformerLM that embeds OOV inputs from their bytes and spells OOV predictions as bytes."""

    def __init__(
        self, cfg: model_configs.ModelConfig, vocab_size: int, oov_id: int, bd: ByteDecoderConfig | None = None
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.bd = bd or ByteDecoderConfig()
        self.oov_id = oov_id
        self.lm = lm_model.TransformerLM(cfg, vocab_size)
        self.span_encoder = ByteSpanEncoder(self.bd, cfg.hidden_size)
        self.span_decoder = ByteSpanDecoder(self.bd, cfg.hidden_size)
        for sub in (self.span_encoder, self.span_decoder):
            sub.apply(self.lm._init_weights)

    def num_parameters(self) -> dict[str, int]:
        count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        return {"lm": count(self.lm), "span_encoder": count(self.span_encoder), "span_decoder": count(self.span_decoder)}

    def _trunk(
        self, input_ids: torch.Tensor, span_bytes: torch.Tensor, span_lens: torch.Tensor, oov_idx_in: torch.Tensor
    ) -> torch.Tensor:
        """Return normed final hidden states, embedding OOV inputs from their bytes."""
        x = self.lm.embed(input_ids)
        b, t = torch.nonzero(oov_idx_in >= 0, as_tuple=True)
        if len(b):
            k = oov_idx_in[b, t]
            emb = self.span_encoder(span_bytes[b, k], span_lens[b, k])
            x = x.index_put((b, t), emb.to(x.dtype))
        for block in self.lm.blocks:
            if self.cfg.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.lm.norm(x)

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None, span_bytes: torch.Tensor,
        span_lens: torch.Tensor, oov_idx: torch.Tensor,
    ) -> ByteDecoderOutput:
        """Return a ByteDecoderOutput; oov_idx is (B, T+1) when labels are given, else (B, T)."""
        T = input_ids.size(1)
        h = self._trunk(input_ids, span_bytes, span_lens, oov_idx[:, :T])
        if labels is None:
            return ByteDecoderOutput(None, None, None, 0, 0, self.lm.lm_head(h), h)

        valid = labels != -100
        n_tokens = int(valid.sum())
        logits = None
        if self.cfg.loss_chunk_size > 0:
            token_loss = ops.chunked_cross_entropy(
                h.reshape(-1, h.size(-1)), self.lm.lm_head.weight, labels.reshape(-1), self.cfg.loss_chunk_size
            )
        else:
            logits = self.lm.lm_head(h)
            token_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)

        tgt_idx = oov_idx[:, 1 : T + 1]
        b, t = torch.nonzero((tgt_idx >= 0) & valid, as_tuple=True)
        k = tgt_idx[b, t]
        byte_nll, byte_count = self.span_decoder.nll(h[b, t], span_bytes[b, k], span_lens[b, k])
        loss = (token_loss * n_tokens + self.bd.oov_weight * byte_nll) / max(n_tokens, 1)
        return ByteDecoderOutput(loss, token_loss, byte_nll, byte_count, len(b), logits, h)

    @torch.no_grad()
    def generate(
        self, input_ids: torch.Tensor, span_bytes: torch.Tensor, span_lens: torch.Tensor, oov_idx: torch.Tensor,
        max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extend a batch-size-1 prompt without a KV cache, returning (ids, span_bytes, span_lens, oov_idx)."""
        assert input_ids.size(0) == 1, "generate is batch-size-1"
        self.eval()
        cap = self.bd.span_cap
        for _ in range(max_new_tokens):
            T = input_ids.size(1)
            lo = max(0, T - self.cfg.max_seq_len)
            h = self._trunk(input_ids[:, lo:], span_bytes, span_lens, oov_idx[:, lo:])
            next_id = self._sample(self.lm.lm_head(h)[:, -1, :], temperature, top_k)
            if int(next_id) == self.oov_id:
                span = self._decode_span(h[:, -1, :], temperature, top_k)
                row = torch.zeros(1, 1, cap, dtype=span_bytes.dtype, device=span_bytes.device)
                row[0, 0, : len(span)] = torch.tensor(span, dtype=span_bytes.dtype, device=span_bytes.device)
                new_idx = span_bytes.size(1)
                span_bytes = torch.cat([span_bytes, row], dim=1)
                span_lens = torch.cat([span_lens, span_lens.new_tensor([[len(span)]])], dim=1)
                step_idx = oov_idx.new_tensor([[new_idx]])
            else:
                step_idx = oov_idx.new_tensor([[-1]])
            input_ids = torch.cat([input_ids, next_id.view(1, 1)], dim=1)
            oov_idx = torch.cat([oov_idx, step_idx], dim=1)
        return input_ids, span_bytes, span_lens, oov_idx

    def _sample(self, logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
        logits = logits / max(temperature, 1e-6)
        if logits.size(-1) > self.lm.vocab_size:
            logits[:, self.lm.vocab_size :] = float("-inf")
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

    def _decode_span(self, cond: torch.Tensor, temperature: float, top_k: int | None) -> list[int]:
        """Sample one span's bytes until EOS or span_cap, with at least 2 bytes."""
        out: list[int] = []
        for step in range(self.bd.span_cap + 1):
            rows = torch.tensor([out], dtype=torch.long, device=cond.device).view(1, len(out))
            logits = self.span_decoder.logits(cond, rows)[:, -1, :]
            if step < 2:
                logits[:, EOS_BYTE] = float("-inf")
            if step == self.bd.span_cap:
                break
            nxt = int(self._sample(logits, temperature, top_k))
            if nxt == EOS_BYTE:
                break
            out.append(nxt)
        return out

