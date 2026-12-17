"""Token-id statistics of packed pretraining shards, for comparing FANTA and BPE shards."""

import argparse
import json
import os
from typing import Any

import numpy as np
import numpy.typing as npt

from systems.pretraining import shard_dataset, tokenizer_adapter

RARE_THRESHOLDS = (1, 10, 100, 1000)

MAX_TOKENS = 2_000_000_000
SEED = 0


def meta_from_prep_checkpoint(shard_dir: str, vocab_json: str) -> shard_dataset.ShardMeta:
    """Rebuild the shards_meta.json fields of an unfinished prep dir from its prep_checkpoint.json and vocab."""
    with open(os.path.join(shard_dir, "prep_checkpoint.json")) as f:
        ckpt = json.load(f)
    hash_buckets = ckpt.get("hash_buckets", 0)
    id_to_bytes, _ = tokenizer_adapter.TokenizerAdapter._span_id_space(vocab_json, hash_buckets)
    vocab_size = len(id_to_bytes) + 1
    return {
        "dtype": "uint16" if vocab_size <= 65536 else "uint32", "vocab_size": vocab_size,
        "eos_id": len(id_to_bytes), "hash_buckets": hash_buckets, "shard_files": ckpt["shard_files"],
    }


def count_ids(
    shard_dir: str, max_tokens: int, seed: int = 0, vocab_json: str | None = None
) -> tuple[npt.NDArray[np.int64], shard_dataset.ShardMeta]:
    """Count ids over about max_tokens (one random chunk per shard) and return them with the shards metadata."""
    if not os.path.exists(os.path.join(shard_dir, "shards_meta.json")) and vocab_json:
        meta = meta_from_prep_checkpoint(shard_dir, vocab_json)
    else:
        meta = shard_dataset.load_shard_meta(shard_dir)
    shards = shard_dataset.open_shards(shard_dir, meta, min_len=1)
    rng = np.random.default_rng(seed)
    per_shard = max(1, max_tokens // len(shards))
    counts = np.zeros(meta["vocab_size"], dtype=np.int64)
    for shard in shards:
        n = min(per_shard, len(shard))
        start = int(rng.integers(0, len(shard) - n + 1))
        counts += np.bincount(shard[start : start + n].astype(np.int64), minlength=len(counts))[: len(counts)]
    return counts, meta


def entropy_bits(counts: npt.NDArray[np.int64]) -> float:
    total = counts.sum()
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def summarize(counts: npt.NDArray[np.int64], meta: shard_dataset.ShardMeta, bytes_per_token: float | None) -> dict[str, Any]:
    """Split ids into byte, vocab-span, hash-bucket and eos classes and derive the rare-id tail."""
    total = int(counts.sum())
    eos_id = meta["eos_id"]
    hash_buckets = meta.get("hash_buckets", 0)
    hash_base = eos_id - hash_buckets  # eos_id == len(id_to_bytes); the hash range comes just before it
    byte_n = int(counts[:256].sum())
    hash_n = int(counts[hash_base:eos_id].sum()) if hash_buckets else 0
    eos_n = int(counts[eos_id]) if eos_id < len(counts) else 0
    span_n = total - byte_n - hash_n - eos_n
    seen = counts > 0
    h = entropy_bits(counts)
    out: dict[str, Any] = {
        "tokens": total,
        "vocab_size": len(counts),
        "ids_seen": int(seen.sum()),
        "byte_share": byte_n / total,
        "span_share": span_n / total,
        "hash_share": hash_n / total,
        "unigram_entropy_bits": h,
        "effective_vocab": 2**h,
        "top1000_mass": float(np.sort(counts)[::-1][:1000].sum() / total),
        "rare": {t: int(((counts > 0) & (counts < t)).sum()) for t in RARE_THRESHOLDS},
        "rare_mass_lt100": float(counts[counts < 100].sum() / total),
    }
    if hash_buckets:
        hc = counts[hash_base:eos_id]
        out["hash_buckets_used"] = int((hc > 0).sum())
        out["hash_top_bucket_share_of_hash"] = float(hc.max() / hc.sum()) if hc.sum() else 0.0
    if bytes_per_token:
        out["unigram_bits_per_byte"] = h / bytes_per_token
    return out


def print_summary(label: str, s: dict[str, Any]) -> None:
    print(f"== {label}: {s['tokens']:,} tokens sampled, vocab_size={s['vocab_size']:,}, ids seen={s['ids_seen']:,}")
    print(f"  id classes: bytes {s['byte_share']:.1%} | vocab spans {s['span_share']:.1%} | hash {s['hash_share']:.1%}")
    print(f"  unigram entropy {s['unigram_entropy_bits']:.2f} bits/token (effective vocab {s['effective_vocab']:,.0f}); "
          f"top-1000 ids carry {s['top1000_mass']:.1%}")
    tail = ", ".join(f"<{t}: {n:,}" for t, n in s["rare"].items())
    print(f"  ids seen fewer than N times -> {tail}; tokens on ids with <100 occurrences: {s['rare_mass_lt100']:.2%}")
    if "hash_buckets_used" in s:
        print(f"  hash buckets used {s['hash_buckets_used']:,}; busiest bucket = {s['hash_top_bucket_share_of_hash']:.1%} of hash tokens")
    if "unigram_bits_per_byte" in s:
        print(f"  unigram entropy {s['unigram_bits_per_byte']:.3f} bits/byte")


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-id statistics of packed pretraining shards.")
    parser.add_argument("--shard-dir", action="append", required=True,
                         help="Repeatable; DIR::VOCAB_JSON for a prep without shards_meta.json.")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    results = {}
    for spec in args.shard_dir:
        shard_dir, _, vocab_json = spec.partition("::")
        counts, meta = count_ids(shard_dir, MAX_TOKENS, SEED, vocab_json or None)
        results[spec] = summarize(counts, meta, None)
        print_summary(spec, results[spec])
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
