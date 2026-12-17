"""Cut rate of each FLORES+ sentence's words in different contexts, as controls for the tokenizer diagnostics."""

import argparse
import json
import os

from scripts.analysis import tokenization_examples as te
from scripts.analysis.tokenizer_diagnostics import DEFAULT_LANGS, Acc, run, word_spans_bytes
from systems.tokenization.fanta import inference

PREFIXES = (1, 3, 5, 10)
FINAL_PUNCT = ".!?。।"
MAX_SENTENCES = 400

SPLIT = "devtest"
OUT = "output/results/segmenter_controls.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Cut rate of each sentence's own words in different contexts.")
    ap.add_argument("--fanta-ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    args = ap.parse_args()
    model = inference.load_checkpoint(args.fanta_ckpt, device=args.device)
    model.eval()
    groups = te.load_flores(SPLIT)
    result = {}
    for lang in args.langs:
        sents = [g[lang] for g in groups if g[lang].strip()]
        top = min(len(sents) - 1, MAX_SENTENCES + max(PREFIXES))
        contexts = {"alone": (0, 0, None), "suffix": (0, 1, None), **{f"prefix {k}": (k, 0, None) for k in PREFIXES},
                    "nopunct": (0, 0, ""), "exclaim": (0, 0, "!"), "comma": (0, 0, ",")}
        acc = {name: {"last": Acc(), "other": Acc()} for name in contexts}
        offsets = {name: 0.0 for name in contexts}
        tokens = {name: 0 for name in contexts}  # tokens of the whole text under the shipped rule; compare only contexts without prefix or suffix
        n_bytes = {name: 0 for name in contexts}
        for i in range(max(PREFIXES), top):
            for name, (k, after, end) in contexts.items():
                sent = sents[i] if end is None else sents[i].rstrip(FINAL_PUNCT) + end
                ws = word_spans_bytes(sent)
                prefix = " ".join(sents[i - k:i]) + " " if k else ""
                text = prefix + sent + (" " + sents[i + 1] if after else "")
                shift = len(prefix.encode("utf-8"))
                r = run(model, text, args.device)
                offsets[name] += shift
                tokens[name] += int(r["shipped"].sum()) + 1
                n_bytes[name] += len(text.encode("utf-8"))
                for j, (a, b) in enumerate(ws):
                    acc[name]["last" if j == len(ws) - 1 else "other"].add(r, a + shift, b + shift)
        n = top - max(PREFIXES)
        result[lang] = {name: {"mean_start_byte": offsets[name] / n, "mean_tokens": tokens[name] / n, "mean_bytes": n_bytes[name] / n, "last_word": a["last"].row(), "other_words": a["other"].row()} for name, a in acc.items()}
        print(f"\n{lang}  (cut rate of the target sentence's own words; start byte = mean position of the sentence in the text)", flush=True)
        for name, v in result[lang].items():
            print(f"  {name:10s} start byte {v['mean_start_byte']:6.0f}  last word {v['last_word']['cut_shipped']:.3f}  other words {v['other_words']['cut_shipped']:.3f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
