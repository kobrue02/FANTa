"""Score both models on the same FLORES+ devtest sentences for a paired comparison of bits per sentence."""

import argparse
import json
import math
import os

import numpy as np

from common.eval import metrics
from scripts.robustness import gap_levels


SPEC = "configs/data/mix_mid.yml"
GAP_JSON = "output/results/gap_by_language.json"
RESAMPLES = 1000


def load(path: str) -> dict[str, dict[str, np.ndarray]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)["languages"]
    return {lang: {k: np.asarray(v, dtype=float) for k, v in rec.items()} for lang, rec in data.items()}


def pair(f: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return nats and bytes of the sentences both models scored, matched by FLORES group index."""
    common, fi, bi = np.intersect1d(f["group"], b["group"], return_indices=True)
    return f["nats"][fi], b["nats"][bi], f["bytes"][fi], common


def ci(draws: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def analyze(fanta: dict, bpe: dict, levels: dict[str, int] | None = None, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    langs = sorted(set(fanta) & set(bpe))
    paired = {l: pair(fanta[l], bpe[l]) for l in langs}
    langs = [l for l in langs if len(paired[l][3]) > 0]
    per = {}
    for l in langs:
        fn, bn, _, _ = paired[l]
        idx = rng.integers(0, len(fn), size=(n, len(fn)))
        per[l] = {"fanta_nats_per_sentence": float(fn.mean()), "bpe_nats_per_sentence": float(bn.mean()), "ratio": float(fn.mean() / bn.mean()),
                  "ci95": ci(fn[idx].mean(axis=1) / bn[idx].mean(axis=1)), "sentences": int(len(fn))}
    f_cost = np.array([per[l]["fanta_nats_per_sentence"] for l in langs])
    b_cost = np.array([per[l]["bpe_nats_per_sentence"] for l in langs])
    f_bpb = np.array([paired[l][0].sum() / math.log(2) / paired[l][2].sum() for l in langs])
    b_bpb = np.array([paired[l][1].sum() / math.log(2) / paired[l][2].sum() for l in langs])
    # Gini bootstrap: sentences resampled within each language, same indices for both models
    boot = {k: [] for k in ("gini_fanta", "gini_bpe", "gini_diff", "spread_fanta", "spread_bpe")}
    for _ in range(min(n, 500)):
        fc, bc = [], []
        for l in langs:
            fn, bn, _, _ = paired[l]
            i = rng.integers(0, len(fn), len(fn))
            fc.append(fn[i].mean())
            bc.append(bn[i].mean())
        gf, gb = metrics.gini_coefficient(fc), metrics.gini_coefficient(bc)
        boot["gini_fanta"].append(gf)
        boot["gini_bpe"].append(gb)
        boot["gini_diff"].append(gf - gb)
        boot["spread_fanta"].append(max(fc) / min(fc))
        boot["spread_bpe"].append(max(bc) / min(bc))
    out = {"languages": per, "n_languages": len(langs),
           "per_sentence": {"gini_fanta": metrics.gini_coefficient(f_cost), "gini_bpe": metrics.gini_coefficient(b_cost),
                            "spread_fanta": float(f_cost.max() / f_cost.min()), "spread_bpe": float(b_cost.max() / b_cost.min()),
                            "gini_diff_ci95": ci(np.array(boot["gini_diff"])), "gini_fanta_ci95": ci(np.array(boot["gini_fanta"])),
                            "gini_bpe_ci95": ci(np.array(boot["gini_bpe"]))},
           "per_byte_same_sentences": {"gini_fanta": metrics.gini_coefficient(f_bpb), "gini_bpe": metrics.gini_coefficient(b_bpb)},
           "pooled_ratio": float(sum(paired[l][0].sum() for l in langs) / sum(paired[l][1].sum() for l in langs)),
           "median_ratio": float(np.median([per[l]["ratio"] for l in langs])), "share_ratio_above_1": float(np.mean([per[l]["ratio"] > 1 for l in langs]))}
    if levels:
        by_level = {}
        for lvl in sorted({levels[l] for l in langs if l in levels}):
            r = [per[l]["ratio"] for l in langs if levels.get(l) == lvl]
            by_level[str(lvl)] = {"n": len(r), "mean_ratio": float(np.mean(r))}
        out["mean_ratio_by_level"] = by_level
    return out



def sentences_by_language(spec_path: str, langs: list[str], limit: int | None) -> dict[str, list[tuple[int, str]]]:
    from common.data.spec import load_spec
    from common.eval import spec_eval

    corpora = spec_eval.load_eval_corpora(load_spec(spec_path), ["flores_devtest"])
    out: dict[str, list[tuple[int, str]]] = {l: [] for l in langs}
    for i, group in enumerate(corpora.parallel["flores_devtest"]):
        for lang in langs:
            if lang in group and (limit is None or len(out[lang]) < limit):
                text = group[lang]
                out[lang].append((i, text if isinstance(text, str) else bytes(text).decode("utf-8")))
    return {l: v for l, v in out.items() if v}


def collect(args: argparse.Namespace) -> None:
    import torch

    from scripts.analysis import eval_bits_per_byte_by_language as ev
    from systems.pretraining import checkpoint_io, shard_dataset, tokenizer_adapter
    from systems.pretraining.oov import dataset as oov_dataset
    from systems.pretraining.oov import side as oov_side
    from systems.pretraining.oov import train as oov_train

    device = torch.device(args.device)
    amp = torch.bfloat16
    meta = shard_dataset.load_shard_meta(args.shard_dir)
    langs = sorted(set(meta["lang_token_ranges"]).union(
        *(shard_dataset.load_shard_meta(d)["lang_token_ranges"] for d in args.lang_shard_dirs)))
    sents = sentences_by_language(SPEC, langs[: args.max_langs], args.max_sentences)
    is_oov = args.model == "fanta"
    if is_oov:
        cap = int(meta["oov_bytes_cap"])
        adapter = tokenizer_adapter.TokenizerAdapter.load("fanta", args.tokenizer, args.vocab_json, device="cpu", num_hash_buckets=1, oov_bytes_cap=cap)
        model = oov_train.load_oov_model(args.checkpoint, args.shard_dir, args.device)
    else:
        adapter = tokenizer_adapter.TokenizerAdapter.load("bpe", args.tokenizer, device="cpu")
        model = checkpoint_io.load_pretrained_model(args.checkpoint, device=args.device)
    eos = adapter.eos_id

    class Shim:  # the part of OovShardedTokenDataset that nll_oov_parts reads
        items: list[tuple[torch.Tensor, ...]] = []

        def window_at(self, k: int, i: int) -> tuple[torch.Tensor, ...]:
            return self.items[i]

    languages = {}
    for lang, rows in sents.items():
        rec: dict[str, list[float]] = {"group": [], "nats": [], "bytes": []}
        for gi, text in rows:
            if is_oov:
                ids, pieces = adapter.encode_batch_with_oov([text], [lang])[0]
                seq = np.array([eos, *ids, eos], dtype=np.int64)
                lens = np.array([len(p) for p in pieces], dtype=np.uint8)
                data = np.frombuffer(b"".join(pieces), dtype=np.uint8) if pieces else np.empty(0, np.uint8)
                is_o = seq == adapter._hash_base
                idx = np.where(is_o, np.cumsum(is_o) - 1, -1)
                shim = Shim()
                shim.items = [(torch.from_numpy(seq[:-1].copy()), torch.from_numpy(seq[1:].copy()), torch.from_numpy(oov_side.pad_spans(lens, data, cap)),
                               torch.from_numpy(lens.astype(np.int64)), torch.from_numpy(idx.astype(np.int64)))]
                parts = ev.nll_oov_parts(model, shim, [(0, 0)], 1, device, amp)
                nats = sum(parts[k] for k in ev.PARTS)
            else:
                seq = np.array([eos, *adapter.encode(text), eos], dtype=np.int64)
                x = torch.from_numpy(seq[:-1])[None].to(device)
                y = torch.from_numpy(seq[1:])[None].to(device)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp):
                    _, loss = model(x, labels=y)
                nats = float(loss) * (len(seq) - 1)
            rec["group"].append(gi)
            rec["nats"].append(nats)
            rec["bytes"].append(len(text.encode("utf-8")))
        languages[lang] = rec
        print(f"{lang:12s} {len(rows)} sentences, {sum(rec['nats']) / len(rows):.1f} nats per sentence", flush=True)
    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"languages": languages, "checkpoint": args.checkpoint}, f)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare both models in bits per FLORES+ sentence.")
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model", choices=["bpe", "fanta"], required=True)
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--tokenizer", required=True, help="BPE tokenizer JSON or FANTA checkpoint.")
    c.add_argument("--vocab-json", default=None)
    c.add_argument("--shard-dir", required=True, help="Held-out shard dir of this model.")
    c.add_argument("--lang-shard-dirs", nargs="*", default=[], help="Other held-out shard dirs, read for their language lists.")
    c.add_argument("--max-sentences", type=int, default=None)
    c.add_argument("--max-langs", type=int, default=None, help="Quick test: first N languages only.")
    c.add_argument("--device", default="cuda")
    c.add_argument("--json-out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--bpe", required=True)
    a.add_argument("--fanta", required=True)
    a.add_argument("--out", required=True)
    args = p.parse_args()
    if args.action == "collect":
        collect(args)
        return
    levels = None
    if GAP_JSON and os.path.exists(GAP_JSON):
        levels = gap_levels.load_levels(GAP_JSON)
    res = analyze(load(args.fanta), load(args.bpe), levels, RESAMPLES)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    s, b = res["per_sentence"], res["per_byte_same_sentences"]
    print(f"{res['n_languages']} languages | pooled FANTA/BPE nats per sentence {res['pooled_ratio']:.3f}, median per-language ratio {res['median_ratio']:.3f}, "
          f"ratio above 1 in {res['share_ratio_above_1']:.0%} of the languages")
    print(f"Gini per sentence: FANTA {s['gini_fanta']:.4f} {tuple(round(x, 4) for x in s['gini_fanta_ci95'])}, BPE {s['gini_bpe']:.4f} "
          f"{tuple(round(x, 4) for x in s['gini_bpe_ci95'])}, difference {tuple(round(x, 4) for x in s['gini_diff_ci95'])}; "
          f"worst/best FANTA {s['spread_fanta']:.2f}, BPE {s['spread_bpe']:.2f}")
    print(f"Gini per byte on the same sentences: FANTA {b['gini_fanta']:.4f}, BPE {b['gini_bpe']:.4f}")
    for lvl, v in res.get("mean_ratio_by_level", {}).items():
        print(f"level {lvl} (n={v['n']}): mean ratio {v['mean_ratio']:.3f}")


if __name__ == "__main__":
    main()
