"""Plot validation bits per byte of the BPE and FANTA models over the share of pretraining text seen."""

import argparse
import csv
import json
import math
import os

FANTA_RUN = "konradbrg-uni/pretraining/oeflrmg9"
BPE_RUN = "konradbrg-uni/pretraining/w2a2ory1"
FANTA_STEPS, BPE_STEPS = 39409, 49432

DEFAULT_CSV = "output/results/lm_val_curves.csv"
BPE_BYTES_PER_TOKEN = 4.382
OUT_DIR = "output/figures/lm_val_curves"


def collect(args: argparse.Namespace) -> None:
    import wandb  # noqa: PLC0415  only the cluster step needs it

    api = wandb.Api()
    rows = []
    for model, run, key in (("fanta", FANTA_RUN, "val/bits_per_byte"), ("bpe", BPE_RUN, "val/loss")):
        h = api.run(run).history(keys=[key], samples=10000)
        rows += [(model, int(r["_step"]), float(r[key])) for _, r in h.iterrows() if not math.isnan(r[key])]
        print(f"{model}: {sum(1 for r in rows if r[0] == model)} points, last step {max(r[1] for r in rows if r[0] == model)}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "step", "value"])
        w.writerows(rows)


def read(path: str) -> dict[str, list[tuple[int, float]]]:
    series: dict[str, list[tuple[int, float]]] = {"fanta": [], "bpe": []}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            series[r["model"]].append((int(r["step"]), float(r["value"])))
    return {k: sorted(v) for k, v in series.items()}


def pooled(path: str) -> float:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["pooled_bits_per_byte"]


def curves(args: argparse.Namespace) -> dict[str, list[tuple[float, float]]]:
    s = read(DEFAULT_CSV)
    f_last, b_last = s["fanta"][-1][1], s["bpe"][-1][1]
    if args.raw:
        f_scale, bpt = 1.0, BPE_BYTES_PER_TOKEN
    else:
        f_scale = pooled(args.fanta_heldout) / f_last
        bpt = b_last / math.log(2) / pooled(args.bpe_heldout)
    print(f"FANTA: last validation value {f_last:.4f} (step {s['fanta'][-1][0]}), scale {f_scale:.4f}; "
          f"BPE: last validation loss {b_last:.4f} (step {s['bpe'][-1][0]}), bytes per token {bpt:.3f}")
    return {"fanta": [(step / FANTA_STEPS, v * f_scale) for step, v in s["fanta"]],
            "bpe": [(step / BPE_STEPS, v / math.log(2) / bpt) for step, v in s["bpe"]]}


def figure_body(c: dict[str, list[tuple[float, float]]], gb: bool) -> str:
    coords = lambda pts: " ".join(f"({x:.4f},{y:.4f})" for x, y in pts)  # noqa: E731
    xlabel = "Text seen (GB)" if gb else "Text seen (share of the pretraining corpus)"
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    xmin=0, ymax=%.2f," % min(2.5, max(y for _, y in c["fanta"] + c["bpe"])),
        r"    xlabel={%s}, ylabel={Validation bits per byte}," % xlabel,
        r"]",
        r"\addplot[hs bpe, mark=none] coordinates {%s};" % coords(c["bpe"]),
        r"\addlegendentry{BPE}",
        r"\addplot[hs ours, mark=none] coordinates {%s};" % coords(c["fanta"]),
        r"\addlegendentry{FANTa}",
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def main() -> None:
    p = argparse.ArgumentParser(description="Validation bits-per-byte curves of the BPE and FANTA models.")
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect", help="Export the curves from W&B to CSV.")
    c.add_argument("--out", default="output/results/lm_val_curves.csv")
    r = sub.add_parser("render", help="Draw the curves from the CSV.")
    r.add_argument("--fanta-heldout", help="Combined FANTA bits-per-byte file.")
    r.add_argument("--bpe-heldout", help="Combined BPE bits-per-byte file.")
    r.add_argument("--raw", action="store_true", help="Skip scaling to the held-out values.")
    args = p.parse_args()
    if args.action == "collect":
        collect(args)
        return
    if not args.raw and not (args.fanta_heldout and args.bpe_heldout):
        raise SystemExit("render needs --fanta-heldout and --bpe-heldout (or --raw)")
    c_ = curves(args)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "fig_lm_val_curves_body.tex"), "w", encoding="utf-8") as f:
        f.write(figure_body(c_, False))
    print(f"{len(c_['fanta'])} FANTA and {len(c_['bpe'])} BPE points")


if __name__ == "__main__":
    main()
