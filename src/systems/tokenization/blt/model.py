"""Clean-room reimplementation of BLT's byte-level entropy model (Pagnoni et al. 2024)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from systems.tokenization.blt import helpers

DIM = 768
N_LAYERS = 14
N_HEADS = 12
N_KV_HEADS = 12
HEAD_DIM = DIM // N_HEADS
VOCAB_SIZE = 260
NORM_EPS = 1e-5
ROPE_THETA = 10000.0  # the main BLT model uses 500000.0
MULTIPLE_OF = 256
FFN_DIM_MULTIPLIER = 1.0
SLIDING_WINDOW = 512
MAX_PRECOMPUTED_SEQLEN = 8192

# Ids 0-3 are reserved (PAD/BOS/EOS), so byte values are shifted by OFFSET.
OFFSET = 4
BOS_ID = 1
EOS_ID = 2

# Threshold (nats) from the main model's train_args.json, not from entropy_model/params.json.
PATCHING_THRESHOLD = 1.335442066192627

_ENTROPY_MODEL_REPO = "facebook/blt-1b"
# blt-1b ships the same checkpoint as "facebook/blt-entropy", so no second gated repo is needed.
_CHECKPOINT_FILENAME = "entropy_model/consolidated.pth"
# Use consolidated.pth, not consolidated_with_rope.pth, as bytelatent's HF conversion does.


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.wq = nn.Linear(DIM, N_HEADS * HEAD_DIM, bias=False)
        self.wk = nn.Linear(DIM, N_KV_HEADS * HEAD_DIM, bias=False)
        self.wv = nn.Linear(DIM, N_KV_HEADS * HEAD_DIM, bias=False)
        self.wo = nn.Linear(N_HEADS * HEAD_DIM, DIM, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        xq = self.wq(x).view(bsz, seqlen, N_HEADS, HEAD_DIM)
        xk = self.wk(x).view(bsz, seqlen, N_KV_HEADS, HEAD_DIM)
        xv = self.wv(x).view(bsz, seqlen, N_KV_HEADS, HEAD_DIM)
        xq, xk = helpers.apply_rotary_emb(xq, xk, freqs_cis[:seqlen])
        xq, xk, xv = (t.transpose(1, 2) for t in (xq, xk, xv))
        # Build the mask here: bytelatent's local_block_causal helper fails or drops the window under sdpa.
        out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().reshape(bsz, seqlen, -1)
        return self.wo(out)


class _FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        hidden_dim = int(2 * (4 * DIM) / 3)
        hidden_dim = int(FFN_DIM_MULTIPLIER * hidden_dim)
        hidden_dim = MULTIPLE_OF * ((hidden_dim + MULTIPLE_OF - 1) // MULTIPLE_OF)
        self.w1 = nn.Linear(DIM, hidden_dim, bias=False)
        self.w3 = nn.Linear(DIM, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, DIM, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _TransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _Attention()
        self.feed_forward = _FeedForward()
        self.attention_norm = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.ffn_norm = nn.RMSNorm(DIM, eps=NORM_EPS)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x), freqs_cis, attn_mask)
        return h + self.feed_forward(self.ffn_norm(h))


class EntropyLMTransformer(nn.Module):
    """Byte-level causal LM that returns next-byte logits (B, T, VOCAB_SIZE)."""

    def __init__(self) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(VOCAB_SIZE, DIM)
        self.layers = nn.ModuleList([_TransformerBlock() for _ in range(N_LAYERS)])
        self.norm = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.output = nn.Linear(DIM, VOCAB_SIZE, bias=False)
        self.register_buffer(
            "freqs_cis",
            helpers.precompute_freqs_cis(HEAD_DIM, MAX_PRECOMPUTED_SEQLEN, ROPE_THETA),
            persistent=False,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Runs the model on a (B, T) tensor of token ids."""
        _, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        idx = torch.arange(seqlen, device=tokens.device)
        mask = (idx.unsqueeze(0) <= idx.unsqueeze(1)) & (
            (idx.unsqueeze(1) - idx.unsqueeze(0)) < SLIDING_WINDOW
        )
        freqs_cis = self.freqs_cis.to(tokens.device)
        for layer in self.layers:
            h = layer(h, freqs_cis, mask)
        return self.output(self.norm(h))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_entropy_model(device: str = "cpu") -> EntropyLMTransformer:
    """Downloads and loads the facebook/blt entropy model as float32 in eval mode."""
    path = hf_hub_download(_ENTROPY_MODEL_REPO, _CHECKPOINT_FILENAME)
    state_dict = torch.load(path, map_location="cpu")["model"]
    model = EntropyLMTransformer()
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    # strict=True so that key mismatches fail here.
    model.to(device)
    model.eval()
    return model
