"""Export a FANTA byte-decoder checkpoint as a self-contained folder for a Hugging Face model repo."""

import argparse
import dataclasses
import json
import os
import shutil
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from systems.pretraining import model_configs
from systems.pretraining import shard_dataset
from systems.pretraining import tokenizer_adapter
from systems.pretraining.oov import model as model_oov
from systems.pretraining.oov import train as oov_train

FORMAT_VERSION = 1
WEIGHTS, CONFIG, VOCAB, TOKENIZER_WEIGHTS = "model.safetensors", "config.json", "vocab.json", "segmenter.pt"

DTYPE = "bfloat16"


def export_model(model: model_oov.FantaWithByteDecoderModel, meta: dict[str, Any], out_dir: str, dtype: str = "bfloat16",
                 extra: dict[str, Any] | None = None) -> None:
    """Write weights (cast to `dtype`, on a copy) and config.json."""
    os.makedirs(out_dir, exist_ok=True)
    state, seen, tied = {}, {}, {}
    for k, v in model.state_dict().items():  # a tied tensor (tie_embeddings) is written once; config.json lists the alias
        ptr = v.data_ptr()
        if ptr in seen:
            tied[k] = seen[ptr]
            continue
        seen[ptr] = k
        state[k] = v.to(getattr(torch, dtype)) if v.is_floating_point() else v
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(out_dir, WEIGHTS))
    config = {
        "format_version": FORMAT_VERSION, "model_type": "fanta-byte-decoder", "dtype": dtype,
        "vocab_size": int(meta["vocab_size"]), "oov_id": int(meta["oov_id"]), "oov_bytes_cap": int(meta["oov_bytes_cap"]),
        "trunk": dataclasses.asdict(model.cfg), "byte_decoder": dataclasses.asdict(model.bd),
        "parameters": model.num_parameters(), "tied": tied, **(extra or {}),
    }
    with open(os.path.join(out_dir, CONFIG), "w") as f:
        json.dump(config, f, indent=1)


def build_from_config(config: dict[str, Any]) -> model_oov.FantaWithByteDecoderModel:
    if config.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported export format {config.get('format_version')!r} (this code reads {FORMAT_VERSION})")
    trunk = model_configs.ModelConfig(**config["trunk"])
    bd = model_oov.ByteDecoderConfig(**config["byte_decoder"])
    return model_oov.FantaWithByteDecoderModel(trunk, config["vocab_size"], config["oov_id"], bd)


def load_exported(out_dir: str, device: str = "cpu", dtype: str | None = None) -> tuple[model_oov.FantaWithByteDecoderModel, dict[str, Any]]:
    """Rebuild the model from an export folder."""
    with open(os.path.join(out_dir, CONFIG)) as f:
        config = json.load(f)
    model = build_from_config(config)
    missing = model.load_state_dict(load_file(os.path.join(out_dir, WEIGHTS)), strict=False)  # tied aliases are not stored
    if set(missing.missing_keys) != set(config.get("tied", {})) or missing.unexpected_keys:
        raise ValueError(f"export does not match its config: missing {missing.missing_keys}, unexpected {missing.unexpected_keys}")
    if dtype:
        model.to(getattr(torch, dtype))
    return model.to(device).eval(), config


def load_adapter(out_dir: str, config: dict[str, Any], device: str = "cpu") -> tokenizer_adapter.TokenizerAdapter:
    return tokenizer_adapter.TokenizerAdapter.load(
        "fanta", os.path.join(out_dir, TOKENIZER_WEIGHTS), vocab_json_path=os.path.join(out_dir, VOCAB), device=device,
        num_hash_buckets=1, oov_bytes_cap=config["oov_bytes_cap"],
    )


def export(checkpoint: str, shard_dir: str, tokenizer_checkpoint: str, vocab_json: str, out_dir: str, dtype: str = "bfloat16") -> None:
    meta = shard_dataset.load_shard_meta(shard_dir)
    model = oov_train.load_oov_model(checkpoint, shard_dir)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    extra = {"source_step": ckpt.get("step"), "source_checkpoint": os.path.basename(checkpoint)}
    del ckpt
    export_model(model, meta, out_dir, dtype, extra)
    shutil.copyfile(vocab_json, os.path.join(out_dir, VOCAB))
    shutil.copyfile(tokenizer_checkpoint, os.path.join(out_dir, TOKENIZER_WEIGHTS))
    print(f"exported {checkpoint} -> {out_dir} ({dtype}), parameters {model.num_parameters()}")


@torch.no_grad()
def compare(a: model_oov.FantaWithByteDecoderModel, b: model_oov.FantaWithByteDecoderModel, vocab_size: int, oov_id: int, cap: int,
            seq_len: int = 128, seed: int = 0) -> dict[str, float]:
    """Compare next-token log-probs of two models on random ids, including a few OOV positions."""
    g = torch.Generator().manual_seed(seed)
    seq_len = min(seq_len, a.cfg.max_seq_len)
    ids = torch.randint(0, vocab_size - 1, (1, seq_len), generator=g)
    ids[0, ::17] = oov_id
    is_oov = ids == oov_id
    oov_idx = torch.where(is_oov, is_oov.cumsum(1) - 1, torch.full_like(ids, -1))
    k = max(int(is_oov.sum()), 1)
    span_lens = torch.randint(2, cap + 1, (1, k), generator=g)
    span_bytes = torch.randint(0, 256, (1, k, cap), generator=g).to(torch.uint8)
    outs = []
    for m in (a, b):
        dev = next(m.parameters()).device
        out = m(ids.to(dev), None, span_bytes.to(dev), span_lens.to(dev), oov_idx.to(dev))
        outs.append(torch.log_softmax(out.logits.float().cpu(), -1))
    diff = (outs[0] - outs[1]).abs()
    return {"max_abs_logprob_diff": float(diff.max()), "mean_abs_logprob_diff": float(diff.mean()),
            "top1_agreement": float((outs[0].argmax(-1) == outs[1].argmax(-1)).float().mean())}


def main() -> None:
    p = argparse.ArgumentParser(description="Export a FANTA byte-decoder checkpoint as a Hugging Face model folder.")
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("export", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--checkpoint", required=True)
        s.add_argument("--shard-dir", required=True)
        s.add_argument("--out-dir", required=True)
        if name == "export":
            s.add_argument("--tokenizer-checkpoint", required=True)
            s.add_argument("--vocab-json", required=True)
        else:
            s.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.action == "export":
        export(args.checkpoint, args.shard_dir, args.tokenizer_checkpoint, args.vocab_json, args.out_dir, DTYPE)
        return
    meta = shard_dataset.load_shard_meta(args.shard_dir)
    src = oov_train.load_oov_model(args.checkpoint, args.shard_dir, args.device)
    exported, config = load_exported(args.out_dir, args.device)
    print(json.dumps(compare(src, exported, config["vocab_size"], config["oov_id"], config["oov_bytes_cap"]), indent=1))


if __name__ == "__main__":
    main()
