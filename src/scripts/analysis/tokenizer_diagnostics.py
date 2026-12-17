"""Why the FANTA tokenizer cuts the last word of a sentence, and cuts more in longer texts."""

import argparse
import json
import os

import torch

from common.utils import bytes_utils
from scripts.analysis import tokenization_examples as te
from scripts.analysis.whole_word_spans import words
from systems.tokenization.fanta import induction, inference

DEFAULT_LANGS = ["eng_Latn", "deu_Latn", "tur_Latn", "fin_Latn", "hin_Deva"]
BUCKETS = (0, 128, 256, 384, 512, 768, 1024, 10**9)

SPLIT = "devtest"
OUT = "output/results/segmenter_diagnostics.json"


@torch.no_grad()
def run(model, text: str, device: str) -> dict[str, object]:
    t = bytes_utils.bytes_to_tensor(text, device)
    out = model(t.unsqueeze(0), torch.tensor([t.shape[0]], device=device))
    p = out.frontier_prob[0].cpu()
    mu = out.mu[0].cpu()
    shipped = torch.tensor(induction.induce_boundaries(model, t, device=device))  # action[t-1]=1 means a block starts at t
    cut_before = torch.zeros_like(p, dtype=torch.bool)
    cut_before[1:] = shipped[:-1].bool()
    return {"p": p, "mu": mu, "shipped": cut_before, "thresh": p > 0.5}


def word_spans_bytes(text: str) -> list[tuple[int, int]]:
    char_byte, off = [], 0
    for ch in text:
        char_byte.append(off)
        off += len(ch.encode("utf-8"))
    char_byte.append(off)
    return [(char_byte[a], char_byte[b]) for a, b in words(text)]


class Acc:
    def __init__(self) -> None:
        self.n = self.cut_s = self.cut_t = 0
        self.p_sum = self.p_n = 0.0

    def add(self, r: dict, s: int, e: int) -> None:
        self.n += 1
        self.cut_s += bool(r["shipped"][s + 1:e].any())
        self.cut_t += bool(r["thresh"][s + 1:e].any())
        if e - s > 1:
            self.p_sum += float(r["p"][s + 1:e].sum())
            self.p_n += e - s - 1

    def row(self) -> dict[str, float]:
        return {"words": self.n, "cut_shipped": self.cut_s / max(self.n, 1), "cut_threshold": self.cut_t / max(self.n, 1), "mean_p_inside": self.p_sum / max(self.p_n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnose why FANTA cuts last words and cuts more in longer texts.")
    ap.add_argument("--fanta-ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    ap.add_argument("--chunk", type=int, default=10)
    args = ap.parse_args()
    model = inference.load_checkpoint(args.fanta_ckpt, device=args.device)
    model.eval()
    groups = te.load_flores(SPLIT)
    result = {}
    for lang in args.langs:
        sents = [g[lang] for g in groups if g[lang].strip()]
        last, other = Acc(), Acc()
        tokens = {"shipped": 0, "threshold": 0}
        n_bytes = 0
        sum_p = rounded = 0.0
        for s in sents:
            r = run(model, s, args.device)
            ws = word_spans_bytes(s)
            for i, (a, b) in enumerate(ws):
                (last if i == len(ws) - 1 else other).add(r, a, b)
            tokens["shipped"] += int(r["shipped"].sum()) + 1
            tokens["threshold"] += int(r["thresh"][1:].sum()) + 1
            n_bytes += len(s.encode("utf-8"))
            sum_p += float(r["p"].sum())
            rounded += float(r["mu"][-1].round())
        by_pos = {f"{lo}-{hi if hi < 10**9 else 'end'}": Acc() for lo, hi in zip(BUCKETS, BUCKETS[1:])}
        for i in range(0, len(sents) - args.chunk + 1, args.chunk):
            text = " ".join(sents[i:i + args.chunk])
            r = run(model, text, args.device)
            for a, b in word_spans_bytes(text)[:-1]:
                for (lo, hi), acc in zip(zip(BUCKETS, BUCKETS[1:]), by_pos.values()):
                    if lo <= a < hi:
                        acc.add(r, a, b)
                        break
        result[lang] = {"last_word": last.row(), "other_words": other.row(),
                        "bytes_per_token_shipped": n_bytes / tokens["shipped"], "bytes_per_token_threshold": n_bytes / tokens["threshold"],
                        "sum_p_per_byte": sum_p / n_bytes, "by_byte_position": {k: v.row() for k, v in by_pos.items()}}
        print(f"\n{lang}: B/tok shipped rule {n_bytes / tokens['shipped']:.2f}, threshold p>0.5 {n_bytes / tokens['threshold']:.2f}, sum(p) per byte {sum_p / n_bytes:.4f}", flush=True)
        for name, acc in (("last word ", last), ("other words", other)):
            r = acc.row()
            print(f"  {name}: cut shipped {r['cut_shipped']:.3f} threshold {r['cut_threshold']:.3f}  mean p inside {r['mean_p_inside']:.4f}", flush=True)
        print("  by absolute byte position (chunked text), words not last in the chunk:")
        for k, v in by_pos.items():
            r = v.row()
            print(f"    {k:>9s}: n {r['words']:5d} cut shipped {r['cut_shipped']:.3f} threshold {r['cut_threshold']:.3f} mean p inside {r['mean_p_inside']:.4f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
