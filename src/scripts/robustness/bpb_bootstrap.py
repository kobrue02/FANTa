"""Bootstrap confidence intervals (over documents, not seeds) for the FANTA-BPE bits-per-byte gap."""

import argparse
import json
import math
import os

import numpy as np

from scripts.robustness import gap_levels


GAP_JSON = "output/results/gap_by_language.json"
RESAMPLES = 2000


def load_windows(paths: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Union the window records of several collect files with disjoint language sets."""
    langs: dict[str, dict[str, np.ndarray]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)["languages"]
        dup = set(langs) & set(data)
        if dup:
            raise ValueError(f"languages in more than one file: {sorted(dup)[:5]}")
        langs.update({lang: {k: np.asarray(v, dtype=float) for k, v in rec.items() if isinstance(v, list)} for lang, rec in data.items()})
    return langs


def resample_bpb(nats: np.ndarray, nbytes: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Bits per byte of n bootstrap resamples of the windows."""
    idx = rng.integers(0, len(nats), size=(n, len(nats)))
    return nats[idx].sum(axis=1) / math.log(2) / nbytes[idx].sum(axis=1)


def bootstrap_gap(f: dict[str, np.ndarray], b: dict[str, np.ndarray], n: int = 2000, seed: int = 0) -> dict[str, float | np.ndarray]:
    """Gap bpb(FANTA)/bpb(BPE) of one language: point value and bootstrap draws."""
    rng = np.random.default_rng(seed)
    fb = resample_bpb(f["nats"], f["bytes"], n, rng)
    bb = resample_bpb(b["nats"], b["bytes"], n, rng)
    point = (f["nats"].sum() / f["bytes"].sum()) / (b["nats"].sum() / b["bytes"].sum())
    return {"gap": float(point), "draws": fb / bb}


def ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def analyze(fanta: dict[str, dict[str, np.ndarray]], bpe: dict[str, dict[str, np.ndarray]], levels: dict[str, int] | None = None,
            covariates: dict[str, dict[str, float]] | None = None, n: int = 2000, seed: int = 0) -> dict:
    langs = sorted(set(fanta) & set(bpe))
    rng = np.random.default_rng(seed)
    per = {lang: bootstrap_gap(fanta[lang], bpe[lang], n, seed + i) for i, lang in enumerate(langs)}
    draws = np.stack([per[lang]["draws"] for lang in langs])  # (languages, n)
    gaps = np.array([per[lang]["gap"] for lang in langs])
    out: dict = {"languages": {lang: {"gap": per[lang]["gap"], "ci95": ci(per[lang]["draws"])} for lang in langs}, "n_resamples": n}
    out["share_with_ci_above_1"] = float(np.mean([out["languages"][lang]["ci95"][0] > 1 for lang in langs]))
    # pooled: all bits over all bytes, windows resampled within every language
    pooled = []
    for _ in range(min(n, 500)):
        fn = fb = bn = bb = 0.0
        for lang in langs:
            for rec, acc in ((fanta[lang], "f"), (bpe[lang], "b")):
                idx = rng.integers(0, len(rec["nats"]), len(rec["nats"]))
                s_n, s_b = rec["nats"][idx].sum(), rec["bytes"][idx].sum()
                if acc == "f":
                    fn, fb = fn + s_n, fb + s_b
                else:
                    bn, bb = bn + s_n, bb + s_b
        pooled.append((fn / fb) / (bn / bb))
    point = (sum(fanta[l]["nats"].sum() for l in langs) / sum(fanta[l]["bytes"].sum() for l in langs)) / \
            (sum(bpe[l]["nats"].sum() for l in langs) / sum(bpe[l]["bytes"].sum() for l in langs))
    out["pooled_gap"] = {"gap": float(point), "ci95": ci(np.array(pooled))}
    if levels:
        by_level = {}
        for lvl in sorted({levels[l] for l in langs if l in levels}):
            members = [i for i, l in enumerate(langs) if levels.get(l) == lvl]
            by_level[str(lvl)] = {"n": len(members), "mean_gap": float(gaps[members].mean()), "ci95": ci(draws[members].mean(axis=0))}
        out["mean_gap_by_level"] = by_level
        ok = [i for i, l in enumerate(langs) if l in levels]
        out["gap_vs_level"] = rank_correlation(gaps[ok], draws[ok], np.array([levels[langs[i]] for i in ok], dtype=float), rng)
    for name, values in (covariates or {}).items():
        ok = [i for i, l in enumerate(langs) if l in values]
        out.setdefault("gap_vs_covariate", {})[name] = rank_correlation(gaps[ok], draws[ok], np.array([values[langs[i]] for i in ok]), rng)
    return out


def rank_correlation(gaps: np.ndarray, draws: np.ndarray, x: np.ndarray, rng: np.random.Generator, reps: int = 1000) -> dict:
    """Spearman rho of the gap with x, with 95% intervals over languages alone and languages plus window noise."""
    k = len(gaps)
    lang_only, with_noise = [], []
    for _ in range(reps):
        i = rng.integers(0, k, k)
        lang_only.append(spearman(gaps[i], x[i]))
        d = draws[i, rng.integers(0, draws.shape[1], k)]
        with_noise.append(spearman(d, x[i]))
    return {"rho": spearman(gaps, x), "ci95_languages": ci(np.nan_to_num(lang_only)), "ci95_languages_and_windows": ci(np.nan_to_num(with_noise)), "n": k}



def collect(args: argparse.Namespace) -> None:
    import torch

    from scripts.analysis import eval_bits_per_byte_by_language as ev
    from systems.pretraining import checkpoint_io, shard_dataset, tokenizer_adapter
    from systems.pretraining.oov import dataset as oov_dataset
    from systems.pretraining.oov import train as oov_train

    device = torch.device(args.device)
    amp = torch.bfloat16
    meta = shard_dataset.load_shard_meta(args.shard_dir)
    ranges = meta["lang_token_ranges"]
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    seq_len = ckpt["config"]["seq_len"]
    is_oov = args.model == "fanta"
    del ckpt
    if is_oov:
        adapter = tokenizer_adapter.TokenizerAdapter.load("fanta", args.tokenizer, args.vocab_json, device="cpu", num_hash_buckets=1,
                                                          oov_bytes_cap=int(meta["oov_bytes_cap"]))
        model = oov_train.load_oov_model(args.checkpoint, args.shard_dir, args.device)
        ds = oov_dataset.OovShardedTokenDataset(args.shard_dir, seq_len, num_samples=0)
    else:
        adapter = tokenizer_adapter.TokenizerAdapter.load("bpe", args.tokenizer, device="cpu")
        model = checkpoint_io.load_pretrained_model(args.checkpoint, device=args.device)
        read = ev.reader(shard_dataset.open_shards(args.shard_dir, meta, min_len=1))
    id_bytes = np.array([len(b) for b in adapter._id_to_bytes] + [0], dtype=np.int64)  # the last entry: ids beyond the table (eos) have no bytes
    languages = {}
    for lang, (start, end) in list(ranges.items())[: args.max_langs]:
        windows = ev.target_windows(start, end, seq_len)[: args.max_windows]
        if not windows:
            continue
        rec: dict[str, list[float]] = {"nats": [], "bytes": []}
        if is_oov:
            rec.update({k: [] for k in ev.PARTS})
        for s, mask in windows:
            if is_oov:
                parts = ev.nll_oov_parts(model, ds, [(s, mask)], 1, device, amp)
                rec["nats"].append(sum(parts[k] for k in ev.PARTS))
                for k in ev.PARTS:
                    rec[k].append(parts[k])
                _, y, _, sl, idx = ds.window_at(0, s)
                y, idx = y.numpy()[mask:], idx.numpy()[1:][mask:]
                oov = y == ds.oov_id
                rec["bytes"].append(float(sl.numpy()[idx[oov]].sum() + id_bytes[np.minimum(y[~oov], len(id_bytes) - 1)].sum()))
            else:
                rec["nats"].append(ev.nll_plain(model, [(s, mask)], read, seq_len, 1, device, amp))
                y = read(s, seq_len + 1)[1:][mask:]
                rec["bytes"].append(float(id_bytes[np.minimum(y, len(id_bytes) - 1)].sum()))
        total = meta["bytes_accepted_by_lang"][lang]
        scale = total / max(sum(rec["bytes"]), 1.0) if not args.max_windows else 1.0  # a quick run covers only part of the language
        rec["bytes"] = [b * scale for b in rec["bytes"]]
        languages[lang] = {**rec, "scale": scale, "bytes_accepted": total}
        print(f"{lang:12s} {len(windows)} windows, bytes scale {scale:.4f}, bpb {sum(rec['nats']) / math.log(2) / sum(rec['bytes']):.4f}", flush=True)
    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"languages": languages, "checkpoint": args.checkpoint, "shard_dir": args.shard_dir}, f)


def main() -> None:
    p = argparse.ArgumentParser(description="Bootstrap confidence intervals of the FANTA/BPE bits-per-byte gap.")
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect", help="Per-window losses of one model (GPU).")
    c.add_argument("--model", choices=["bpe", "fanta"], required=True)
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--shard-dir", required=True)
    c.add_argument("--tokenizer", required=True, help="BPE tokenizer JSON or FANTA checkpoint.")
    c.add_argument("--vocab-json", default=None, help="FANTA lookup vocabulary.")
    c.add_argument("--device", default="cuda")
    c.add_argument("--max-langs", type=int, default=None, help="Quick test: first N languages only.")
    c.add_argument("--max-windows", type=int, default=None, help="Quick test: first N windows per language.")
    c.add_argument("--json-out", required=True)
    a = sub.add_parser("analyze", help="Bootstrap intervals of the gap (CPU).")
    a.add_argument("--bpe", nargs="+", required=True)
    a.add_argument("--fanta", nargs="+", required=True)
    a.add_argument("--fanta-bpb", default=None, help="Combined FANTA bits/byte file, adds the OOV share covariate.")
    a.add_argument("--out", required=True)
    args = p.parse_args()
    if args.action == "collect":
        collect(args)
        return
    levels = None
    if GAP_JSON and os.path.exists(GAP_JSON):
        levels = gap_levels.load_levels(GAP_JSON)
    covariates = None
    if args.fanta_bpb:
        with open(args.fanta_bpb, encoding="utf-8") as f:
            langs = json.load(f)["languages"]
        covariates = {"oov_byte_share": {l: v["oov_span_bytes"] / v["bytes"] for l, v in langs.items() if "oov_span_bytes" in v}}
    result = analyze(load_windows(args.fanta), load_windows(args.bpe), levels, covariates, RESAMPLES)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    g = result["pooled_gap"]
    print(f"pooled gap {g['gap']:.3f} (95% {g['ci95'][0]:.3f}-{g['ci95'][1]:.3f}); languages with the whole interval above 1: {result['share_with_ci_above_1']:.0%}")
    for lvl, v in result.get("mean_gap_by_level", {}).items():
        print(f"level {lvl} (n={v['n']}): mean gap {v['mean_gap']:.3f} ({v['ci95'][0]:.3f}-{v['ci95'][1]:.3f})")
    for name, v in [("level", result.get("gap_vs_level"))] + list(result.get("gap_vs_covariate", {}).items()):
        if v:
            print(f"rho(gap, {name}) = {v['rho']:+.2f}; 95% over languages {v['ci95_languages'][0]:+.2f}..{v['ci95_languages'][1]:+.2f}, "
                  f"with window noise {v['ci95_languages_and_windows'][0]:+.2f}..{v['ci95_languages_and_windows'][1]:+.2f}")


if __name__ == "__main__":
    main()
