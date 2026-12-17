"""Validation bits/byte of a train.py checkpoint, comparable with the train_oov byte-decoder runs."""

import argparse
import glob
import math
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader

from scripts.analysis import analyze_shard_token_stats
from systems.pretraining import checkpoint_io, eval_origin, shard_dataset, tokenizer_adapter
from systems.pretraining import train as train_module
from systems.pretraining.oov import train as oov_train

VAL_FRACTION = 0.05
MAX_TOKENS = 10**15


def exact_bytes_per_token(
    counts: npt.NDArray[np.int64], lengths: npt.NDArray[np.float64], extra_bytes: float = 0.0
) -> float:
    """Bytes per token from id counts and lengths; eos counts as a token of length 0, and extra_bytes covers OOV side files."""
    return float((counts * lengths[: len(counts)]).sum() + extra_bytes) / float(counts.sum())


def native_lengths(meta: shard_dataset.ShardMeta, tokenizer_checkpoint: str) -> npt.NDArray[np.float64]:
    """Byte length of every id of a native (bpe, parity_bpe, superbpe) tokenizer, eos last as 0."""
    adapter = tokenizer_adapter.TokenizerAdapter.load(meta["system"], tokenizer_checkpoint)
    lengths = np.array([len(b) for b in adapter._id_to_bytes] + [0], dtype=np.float64)
    if len(lengths) != meta["vocab_size"]:
        raise ValueError(f"{tokenizer_checkpoint} gives vocab_size {len(lengths)}, shard meta says {meta['vocab_size']}")
    return lengths


def twin_bytes_per_token(twin_dir: str, vocab_json: str, max_tokens: int) -> float:
    """Exact bytes/token of a --oov-bytes-cap prep of the same text, standing in for a hash run whose ids carry no length."""
    counts, meta = analyze_shard_token_stats.count_ids(twin_dir, max_tokens)
    if int(counts.sum()) < meta["total_tokens"]:
        raise ValueError("MAX_TOKENS sampled the ids but the side-file bytes cover the whole twin")
    lengths = oov_train.byte_length_table(vocab_json, meta, torch.device("cpu")).numpy()
    side = sum(os.path.getsize(p) for p in glob.glob(os.path.join(twin_dir, "shard_*.oovbytes.bin")))
    return exact_bytes_per_token(counts, lengths, extra_bytes=float(side))


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    meta = shard_dataset.load_shard_meta(args.shard_dir)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt["config"]
    ev = eval_origin.begin_from_args(  # fails loudly if shards and checkpoint disagree on tokenizer or vocab size
        args, "eval", "val_bpb", spec_role="pretrain", checkpoint=args.checkpoint, shard_dir=args.shard_dir,
        model_vocab_size=ckpt.get("vocab_size"), train_dir=ckpt_cfg.get("shard_dir"),
        eval_data={"metric": "bits_per_byte", "split": f"train-shard val stride (val_fraction={VAL_FRACTION}), NOT held-out docs"},
        config={"batch_size": args.batch_size, "num_batches": args.num_batches})
    del ckpt
    seq_len, seed = ckpt_cfg["seq_len"], ckpt_cfg.get("seed", 0)

    if args.bytes_per_token:
        bpt, source = args.bytes_per_token, "--bytes-per-token"
    elif args.twin_shard_dir:
        bpt, source = twin_bytes_per_token(args.twin_shard_dir, args.vocab_json, MAX_TOKENS), "oov twin shards"
    else:
        counts, _ = analyze_shard_token_stats.count_ids(args.shard_dir, MAX_TOKENS)
        bpt = exact_bytes_per_token(counts, native_lengths(meta, args.tokenizer_checkpoint or meta["checkpoint"]))
        source = "tokenizer byte lengths"

    _, val_files = train_module._split_train_val_shard_files(meta["shard_files"], VAL_FRACTION)
    if not val_files:
        raise SystemExit("no validation shards: VAL_FRACTION too small for this many shards")
    dataset = shard_dataset.ShardedTokenDataset(
        args.shard_dir, seq_len, num_samples=args.num_batches * args.batch_size, seed=seed + 999_983, shard_files=val_files
    )
    model = checkpoint_io.load_pretrained_model(args.checkpoint, device=args.device)
    amp = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    nll = tokens = 0.0
    for x, y in DataLoader(dataset, batch_size=args.batch_size):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp != torch.float32):
            _, loss = model(x, labels=y)
        nll += float(loss) * y.numel()
        tokens += y.numel()
    result = {
        "tokens": int(tokens), "token_loss": nll / tokens, "bytes_per_token": bpt, "bytes_per_token_source": source,
        "bits_per_byte": nll / tokens / bpt / math.log(2), "lossy": meta.get("hash_buckets", 0) > 1,
    }
    print(f"{int(tokens):,} val tokens, {result['token_loss']:.4f} nats/token, {bpt:.3f} bytes/token ({source})")
    print(f"bits/byte = {result['bits_per_byte']:.4f}")
    if result["lossy"]:
        print("NOTE: hash targets only pay for choosing the group, not which span in it was meant, so this "
              "bits/byte is optimistic (a lower bound on a lossless model's).")
    ev.finish(result, getattr(args, "json_out", None))
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validation bits per byte of a train.py checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Plain TransformerLM checkpoint from train.py.")
    parser.add_argument("--shard-dir", required=True, help="Shard dir the run trained on.")
    src = parser.add_argument_group("where the bytes/token comes from (pick one; native tokenizers need none)")
    src.add_argument("--tokenizer-checkpoint", default=None, help="Native tokenizer (default: the one in shards_meta.json).")
    src.add_argument("--twin-shard-dir", default=None, help="For hash runs: an --oov-bytes-cap prep of the same text.")
    src.add_argument("--vocab-json", default=None, help="Vocabulary of --twin-shard-dir.")
    src.add_argument("--bytes-per-token", type=float, default=None, help="Manual override.")
    parser.add_argument("--num-batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", default=None)
    eval_origin.add_eval_args(parser, default_role="pretrain")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.twin_shard_dir and not args.vocab_json:
        raise SystemExit("--twin-shard-dir needs --vocab-json (the vocab the twin was prepped with)")
    evaluate(args)


if __name__ == "__main__":
    main()
