"""Per-language bits/byte of a train.py or train_oov checkpoint on a `data_prep --heldout-from` set."""

import argparse
import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from common.eval import metrics
from systems.pretraining import checkpoint_io, eval_origin, shard_dataset
from systems.pretraining.oov import dataset as oov_dataset
from systems.pretraining.oov import train as oov_train

Windows = list[tuple[int, int]]



def target_windows(start: int, end: int, seq_len: int) -> Windows:
    """Return (window_start, leading_targets_to_mask) pairs that score every target of [start, end) exactly once."""
    n_targets = end - start - 1
    if n_targets < seq_len:
        return []
    full, rem = divmod(n_targets, seq_len)
    windows = [(start + i * seq_len, 0) for i in range(full)]
    if rem:
        windows.append((end - 1 - seq_len, seq_len - rem))
    return windows


def reader(shards: list[npt.NDArray[np.integer]]) -> Callable[[int, int], npt.NDArray[np.int64]]:
    """Return read(start, n) over the concatenation of `shards`, as int64."""
    offsets = np.cumsum([0] + [len(s) for s in shards])

    def read(start: int, n: int) -> npt.NDArray[np.int64]:
        parts, pos, end = [], start, start + n
        while pos < end:
            k = int(np.searchsorted(offsets, pos, side="right")) - 1
            take = min(end, int(offsets[k + 1])) - pos
            parts.append(np.asarray(shards[k][pos - int(offsets[k]) : pos - int(offsets[k]) + take], dtype=np.int64))
            pos += take
        return np.concatenate(parts)

    return read


def _masked(y: torch.Tensor, masks: list[int]) -> torch.Tensor:
    y = y.clone()
    for i, m in enumerate(masks):
        y[i, :m] = -100
    return y


@torch.no_grad()
def nll_plain(model: torch.nn.Module, windows: Windows, read: Callable[[int, int], npt.NDArray[np.int64]],
              seq_len: int, batch_size: int, device: torch.device, amp: torch.dtype) -> float:
    """Summed token NLL (nats) of a TransformerLM over `windows`."""
    total = 0.0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        arr = torch.from_numpy(np.stack([read(s, seq_len + 1) for s, _ in chunk]))
        x = arr[:, :-1].contiguous().to(device)
        y = _masked(arr[:, 1:], [m for _, m in chunk]).contiguous().to(device)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp != torch.float32):
            _, loss = model(x, labels=y)
        total += float(loss) * int((y != -100).sum())
    return total


PARTS = ("in_vocab_nats", "oov_decision_nats", "oov_byte_nats")


@torch.no_grad()
def nll_oov_parts(model: torch.nn.Module, ds: oov_dataset.OovShardedTokenDataset, windows: Windows,
                  batch_size: int, device: torch.device, amp: torch.dtype) -> dict[str, float]:
    """Summed lossless NLL (nats) of the byte-decoder model, split into in-vocab, OOV decision and OOV spelling parts."""
    parts = dict.fromkeys((*PARTS, "oov_span_bytes", "oov_targets", "targets"), 0.0)
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        x, y, sb, sl, idx = oov_dataset.collate_oov([ds.window_at(0, s) for s, _ in chunk])
        y = _masked(y, [m for _, m in chunk])
        x, y, sb, sl, idx = (t.to(device) for t in (x, y, sb, sl, idx))
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp != torch.float32):
            out = model(x, y, sb, sl, idx)
            ce = torch.stack([F.cross_entropy(model.lm.lm_head(out.hidden[r]).float(), y[r], ignore_index=-100,
                                              reduction="none") for r in range(len(chunk))])
        valid = y != -100
        is_oov_target = (idx[:, 1:] >= 0) & valid
        parts["in_vocab_nats"] += float(ce[valid & ~is_oov_target].sum())
        parts["oov_decision_nats"] += float(ce[is_oov_target].sum())
        parts["oov_byte_nats"] += float(out.oov_byte_nll)
        span_len = sl.gather(1, idx[:, 1:].clamp(min=0))
        parts["oov_span_bytes"] += float(span_len[is_oov_target].sum())
        parts["oov_targets"] += float(is_oov_target.sum())
        parts["targets"] += float(valid.sum())
    return parts


def breakdown(per_lang: dict[str, dict[str, float]]) -> str:
    """Each language's bits/byte split into in-vocab, OOV decision and OOV spelling, plus OOV shares."""
    rows = [f"{'language':10s}{'in-vocab':>10s}{'oov-dec':>10s}{'oov-bytes':>10s}{'total':>9s}{'oov-bytes%':>12s}"
            f"{'oov tgt%':>10s}{'oov span B%':>12s}{'bits/oovB':>11s}"]
    for lang, v in per_lang.items():
        if "oov_byte_nats" not in v:
            continue
        nb, b = v["bytes"], math.log(2)
        share = v["oov_byte_nats"] / sum(v[k] for k in PARTS)
        rows.append(f"{lang:10s}{v['in_vocab_nats'] / b / nb:10.4f}{v['oov_decision_nats'] / b / nb:10.4f}"
                    f"{v['oov_byte_nats'] / b / nb:10.4f}{v['bits_per_byte']:9.4f}{share:12.1%}"
                    f"{v['oov_targets'] / v['targets']:10.1%}{v['oov_span_bytes'] / nb:12.1%}"
                    f"{v['oov_byte_nats'] / b / max(v['oov_span_bytes'], 1):11.3f}")
    return "\n".join(rows)


def summarize(per_lang: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Add pooled bits/byte and the spread across languages."""
    bpbs = [v["bits_per_byte"] for v in per_lang.values()]
    nats = sum(v["nats"] for v in per_lang.values())
    nbytes = sum(v["bytes"] for v in per_lang.values())
    return {
        "languages": per_lang,
        "pooled_bits_per_byte": nats / math.log(2) / nbytes,
        "mean_bits_per_byte": float(np.mean(bpbs)),
        "max_over_min": max(bpbs) / min(bpbs),
        "gini": metrics.gini_coefficient(bpbs),
    }


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    amp = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    meta = shard_dataset.load_shard_meta(args.shard_dir)
    ranges = meta.get("lang_token_ranges")
    if not ranges:
        raise SystemExit(f"{args.shard_dir} has no lang_token_ranges: prep it with data_prep --heldout-from")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt["config"]
    ev = eval_origin.begin_from_args(  # fails loudly if the held-out shards were prepped with another tokenizer or vocab
        args, "eval", "heldout_bpb", checkpoint=args.checkpoint, shard_dir=args.shard_dir, model_vocab_size=ckpt.get("vocab_size"),
        train_dir=ckpt_cfg.get("shard_dir"), vocab_json=ckpt_cfg.get("vocab_json") or None,
        eval_data={"metric": "bits_per_byte", "split": "heldout prefix layout (positions [0, 500) per source) when --spec is given"},
        config={"batch_size": args.batch_size, "dtype": args.dtype})
    del ckpt
    seq_len = ckpt_cfg["seq_len"]
    is_oov = "oov_weight" in ckpt_cfg
    if bool(meta.get("oov_bytes_cap")) != is_oov:
        raise SystemExit(f"checkpoint is {'a byte-decoder' if is_oov else 'a plain'} model but {args.shard_dir} was "
                         f"{'' if meta.get('oov_bytes_cap') else 'not '}prepped with --oov-bytes-cap")

    if is_oov:
        if len(meta["shard_files"]) != 1:
            raise SystemExit("the byte-decoder path needs the held-out set in ONE shard: re-prep with a larger --shard-size")
        model = oov_train.load_oov_model(args.checkpoint, args.shard_dir, args.device)
        ds = oov_dataset.OovShardedTokenDataset(args.shard_dir, seq_len, num_samples=0)
    else:
        model = checkpoint_io.load_pretrained_model(args.checkpoint, device=args.device)
        read = reader(shard_dataset.open_shards(args.shard_dir, meta, min_len=1))

    per_lang: dict[str, dict[str, float]] = {}
    for lang, (start, end) in ranges.items():
        windows = target_windows(start, end, seq_len)
        if not windows:
            print(f"{lang}: fewer than seq_len={seq_len} target tokens, skipped")
            continue
        parts = nll_oov_parts(model, ds, windows, args.batch_size, device, amp) if is_oov else {}
        nats = sum(parts[k] for k in PARTS) if is_oov else nll_plain(model, windows, read, seq_len, args.batch_size, device, amp)
        nbytes = meta["bytes_accepted_by_lang"][lang]
        per_lang[lang] = {"nats": nats, "bytes": nbytes, "targets": end - start - 1,
                          "bits_per_byte": nats / math.log(2) / nbytes, **parts}
        print(f"{lang:14s} {per_lang[lang]['bits_per_byte']:.4f} bits/byte ({end - start:,} tokens, {nbytes:,} bytes)")
    result = summarize(per_lang)
    result["lossy"] = meta.get("hash_buckets", 0) > 1
    print(f"pooled {result['pooled_bits_per_byte']:.4f} | mean over languages {result['mean_bits_per_byte']:.4f} | "
          f"worst/best {result['max_over_min']:.2f}x | gini {result['gini']:.4f}")
    if result["lossy"]:
        print("NOTE: hash targets only pay for choosing the group, so this is optimistic (a lower bound).")
    if is_oov:
        print("\n" + breakdown(per_lang))
    ev.finish(result, getattr(args, "json_out", None))
    return result


def compare(results: dict[str, dict[str, Any]]) -> str:
    """Table of per-language bits/byte, one column per model, later columns with the change vs the first."""
    names = list(results)
    langs = list(results[names[0]]["languages"])
    head = f"{'language':14s}" + "".join(f"{n:>22s}" for n in names)
    rows = [head]
    for lang in langs:
        base = results[names[0]]["languages"][lang]["bits_per_byte"]
        cells = []
        for i, n in enumerate(names):
            v = results[n]["languages"][lang]["bits_per_byte"]
            cells.append(f"{v:.4f}" if i == 0 else f"{v:.4f} ({v / base - 1:+.1%})")
        rows.append(f"{lang:14s}" + "".join(f"{c:>22s}" for c in cells))
    for label, key in (("pooled", "pooled_bits_per_byte"), ("mean", "mean_bits_per_byte"),
                       ("worst/best", "max_over_min"), ("gini", "gini")):
        rows.append(f"{label:14s}" + "".join(f"{results[n][key]:>22.4f}" for n in names))
    return "\n".join(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Per-language held-out bits per byte of a train.py or train_oov checkpoint.")
    parser.add_argument("--checkpoint")
    parser.add_argument("--shard-dir", help="Held-out data_prep shard dir made with the same tokenizer as the checkpoint.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", default=None)
    eval_origin.add_eval_args(parser)
    parser.add_argument("--compare", nargs="+", metavar="NAME=RESULT_JSON", default=None,
                        help="Print a per-language table of earlier --json-out files instead of evaluating; the first is the reference.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.compare:
        pairs = [a.split("=", 1) for a in args.compare]
        print(compare({name: json.load(open(path)) for name, path in pairs}))
        return
    if not (args.checkpoint and args.shard_dir):
        raise SystemExit("--checkpoint and --shard-dir are required (or use --compare)")
    evaluate(args)


if __name__ == "__main__":
    main()
