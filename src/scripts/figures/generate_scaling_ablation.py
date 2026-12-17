"""Turn the BPE-vs-FANTA token-budget ablation into a CSV, a table and pgfplots figures."""

import argparse
import csv
import json
import math
import os

import numpy as np

from scripts.figures.common import tikz

FIELDS = ["tokenizer", "trunk_tokens", "bytes", "pooled_bpb", "mean_bpb", "max_over_min", "gini", "languages"]
LABELS = {"bpe": "BPE", "fanta": "FANTa"}


def parse_run(spec: str) -> tuple[str, float, str]:
    tokenizer, tokens, path = spec.split(",", 2)
    return tokenizer, float(tokens), path


def parse_bytes_per_token(items: list[str]) -> dict[str, float]:
    return {k: float(v) for k, v in (item.split("=", 1) for item in items)}


def collect(runs: list[str], bytes_per_token: dict[str, float]) -> list[dict]:
    rows = []
    for spec in runs:
        tokenizer, tokens, path = parse_run(spec)
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        rows.append({
            "tokenizer": tokenizer, "trunk_tokens": int(tokens),
            "bytes": int(tokens * bytes_per_token[tokenizer]) if tokenizer in bytes_per_token else "",
            "pooled_bpb": r["pooled_bits_per_byte"], "mean_bpb": r["mean_bits_per_byte"],
            "max_over_min": r["max_over_min"], "gini": r["gini"], "languages": len(r["languages"]),
        })
    return sorted(rows, key=lambda row: (row["tokenizer"], row["trunk_tokens"]))


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{**row, "trunk_tokens": int(row["trunk_tokens"]), "bytes": int(row["bytes"]) if row["bytes"] else None,
                 **{k: float(row[k]) for k in ("pooled_bpb", "mean_bpb", "max_over_min", "gini")}} for row in csv.DictReader(f)]


def gen_table_tex(rows: list[dict], out_dir: str) -> str:
    body = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Tokenizer & Tokens (B) & Pooled bpb & Mean bpb & Worst/best & Gini \\", r"\midrule"]
    for row in rows:
        body.append(r"%s & %.2f & %.4f & %.4f & %.2f$\times$ & %.4f \\" % (
            LABELS.get(row["tokenizer"], row["tokenizer"]), row["trunk_tokens"] / 1e9, row["pooled_bpb"], row["mean_bpb"],
            row["max_over_min"], row["gini"]))
    body += [r"\bottomrule", r"\end{tabular}"]
    full_tex, _ = tikz.write_standalone_and_body(
        "scaling_ablation_table", [r"\documentclass{standalone}", r"\usepackage{booktabs}"], body, out_dir)
    return full_tex


def write_body(name: str, body: list[str], out_dir: str) -> str:
    path = os.path.join(out_dir, f"fig_{name}_body.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(body))
    return path


def log_ticks(xs: list[float]) -> str:
    """Log-axis ticks at the measured values, avoiding fractional exponent labels."""
    return "xtick={%s}, xticklabels={%s}, minor xtick={}," % (",".join(f"{x:.3f}" for x in xs), ",".join(f"{x:.0f}" for x in xs))


def gen_curve_tex(rows: list[dict], x_key: str, xlabel: str, name: str, out_dir: str) -> str:
    """Pooled bits/byte against x_key on a log axis, one series per tokenizer."""
    styles = {"bpe": "hs bpe", "fanta": "hs ours"}
    body = [r"\begin{tikzpicture}", r"\begin{axis}[", f"  xlabel={{{xlabel}}}, ylabel={{Pooled bits per byte (held-out)}}, xmode=log,", f"  {log_ticks(sorted({row[x_key] / 1e9 for row in rows if row[x_key]}))}", r"]"]
    for tokenizer in sorted({row["tokenizer"] for row in rows}):
        pts = [(row[x_key] / 1e9, row["pooled_bpb"]) for row in rows if row["tokenizer"] == tokenizer and row[x_key]]
        body.append(r"\addplot[%s, mark=*] coordinates {" % styles.get(tokenizer, "hs ours") + " ".join(f"({x:.4f},{y:.4f})" for x, y in pts) + "};")
        body.append(r"\addlegendentry{%s}" % LABELS.get(tokenizer, tokenizer))
    body += [r"\end{axis}", r"\end{tikzpicture}"]
    return write_body(name, body, out_dir)


def gap_points(rows: list[dict]) -> list[tuple[float, float]]:
    """Return (text seen in GB, FANTA/BPE pooled bits per byte) per budget; budgets pair up in order."""
    bpe = sorted((r for r in rows if r["tokenizer"] == "bpe"), key=lambda r: r["trunk_tokens"])
    fanta = sorted((r for r in rows if r["tokenizer"] == "fanta"), key=lambda r: r["trunk_tokens"])
    if len(bpe) != len(fanta):
        raise SystemExit(f"{len(bpe)} BPE and {len(fanta)} FANTA runs: the budgets do not pair up")
    return [((b["bytes"] or b["trunk_tokens"]) / 1e9, f["pooled_bpb"] / b["pooled_bpb"]) for b, f in zip(bpe, fanta)]


def gen_gap_tex(rows: list[dict], name: str, out_dir: str, doublings: float = 1.0) -> str:
    """Plot the FANTA/BPE gap against text seen, with a dotted log-linear extrapolation over `doublings`."""
    pts = gap_points(rows)
    xs, ys = zip(*pts)
    slope = float(np.polyfit(np.log(xs), ys, 1)[0])
    x_end = xs[-1] * 2 ** doublings
    y_end = ys[-1] + slope * math.log(x_end / xs[-1])
    xlabel = "Text seen (GB)" if all(r["bytes"] for r in rows) else "Text seen (B BPE tokens)"
    body = [r"\begin{tikzpicture}", r"\begin{axis}[", f"  xlabel={{{xlabel}}}, ylabel={{Bits per byte relative to BPE}}, xmode=log,",
            f"  xmin={xs[0] / 1.3:.3f}, xmax={x_end * 1.3:.3f}, ymin=0.95, ymax={max(ys) + 0.04:.2f}, ytick={{1.0,1.1,1.2,1.3}},",
            f"  {log_ticks(list(xs) + [x_end])}", r"]",
            r"\addplot[hs ours, mark=*] coordinates {%s};" % " ".join(f"({x:.4f},{y:.4f})" for x, y in pts),
            r"\addlegendentry{FANTa / BPE}",
            r"\addplot[hs ours, dotted, mark=none] coordinates {(%.4f,%.4f) (%.4f,%.4f)};" % (xs[-1], ys[-1], x_end, y_end),
            r"\addlegendentry{straight-line continuation (illustration)}",
            r"\addplot[hs ref, color=colBpe, forget plot] coordinates {(%.4f,1) (%.4f,1)};" % (xs[0] / 1.3, x_end * 1.3),
            r"\end{axis}", r"\end{tikzpicture}"]
    print("gap " + ", ".join(f"{x:.1f} GB: {y:.3f}" for x, y in pts) + f"; slope {slope:+.3f} per e-fold of text; dotted line ends at {x_end:.1f} GB: {y_end:.3f}")
    return write_body(name, body, out_dir)


def render(rows: list[dict], out_dir: str, doublings: float = 1.0) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    tikz.assert_well_formed(gen_table_tex(rows, out_dir), "fig_scaling_ablation_table.tex", expected_tikzpictures=0)
    written = ["scaling_ablation_table"]
    plots = [("trunk_tokens", "Trunk tokens seen (B)", "scaling_ablation_tokens")]
    if all(row["bytes"] for row in rows):
        plots.append(("bytes", "Text seen (GB)", "scaling_ablation_bytes"))
    for key, xlabel, name in plots:
        gen_curve_tex(rows, key, xlabel, name, out_dir)
        written.append(name)
    gen_gap_tex(rows, "scaling_ablation_gap", out_dir, doublings)
    return written + ["scaling_ablation_gap"]


def main() -> None:
    p = argparse.ArgumentParser(description="Table and figures of the BPE vs FANTA token-budget ablation.")
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--run", action="append", required=True, metavar="TOKENIZER,TRUNK_TOKENS,JSON")
    c.add_argument("--bytes-per-token", nargs="*", default=[], metavar="TOKENIZER=X", help="Training-text bytes per trunk token.")
    c.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("--results", required=True)
    r.add_argument("--output-dir", required=True)
    r.add_argument("--doublings", type=float, default=1.0, help="Doublings of text covered by the dotted extrapolation of the gap.")
    args = p.parse_args()
    if args.action == "collect":
        rows = collect(args.run, parse_bytes_per_token(args.bytes_per_token))
        write_csv(rows, args.out)
        print(f"{len(rows)} runs -> {args.out}")
        return
    print("wrote " + ", ".join(render(read_csv(args.results), args.output_dir, args.doublings)) + f" to {args.output_dir}")


if __name__ == "__main__":
    main()
