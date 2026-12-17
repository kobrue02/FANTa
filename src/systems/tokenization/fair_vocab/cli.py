"""Builds the fair-allocation FANTA vocabulary from a span-count pickle."""

import argparse
import pickle

from common.utils import vocab
from systems.tokenization.fair_vocab import select


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build the fair-allocation FANTA vocabulary from saved span counts.")
    p.add_argument("--load-token-freq", required=True, help="Pickle of per-language span counts.")
    p.add_argument("--vocab-size", type=int, default=50000)
    p.add_argument("--target", choices=select.TARGETS, default="tokens")
    p.add_argument("--out", required=True, help="Vocabulary JSON path.")
    p.add_argument("--stats-out", default="", help="Stats JSON path ('' skips).")
    p.add_argument("--vocab-preview", type=int, default=20)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    print(f"loading token_freq from {args.load_token_freq} ...")
    with open(args.load_token_freq, "rb") as f:
        token_freq = pickle.load(f)
    print(f"loaded token_freq for {len(token_freq)} languages")
    entries = select.fair_vocab_with_stats(token_freq, args.vocab_size, args.target)
    if len(entries) < args.vocab_size:
        print(f"warning: only {len(entries)} distinct multi-byte spans exist (< {args.vocab_size})")
    for span, total, per_lang in entries[: args.vocab_preview]:
        langs = ", ".join(f"{l}:{c}" for l, c in sorted(per_lang.items(), key=lambda kv: -kv[1])[:8])
        print(f"  {total:8d}  {span!r:20s} [{langs}]")
    vocab.save_vocab_json(entries, args.out)
    print(f"saved vocab ({len(entries)} entries) to {args.out}")
    if args.stats_out:
        vocab.save_vocab_stats(entries, args.stats_out)
        print(f"saved per-entry frequency/language stats to {args.stats_out}")


if __name__ == "__main__":
    main()
