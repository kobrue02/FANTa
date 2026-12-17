"""Fill model_card_template.md from the bits/byte results and a JSON of placeholder values."""

import argparse
import json
import os
import re

TEMPLATE = os.path.join(os.path.dirname(__file__), "model_card_template.md")
PLACEHOLDER = re.compile(r"\{\{([A-Z_0-9]+)\}\}")


def summary_table(fanta: dict, bpe: dict) -> str:
    rows = [("Pooled bits/byte (byte-weighted)", "pooled_bits_per_byte", "{:.4f}"), ("Mean over languages", "mean_bits_per_byte", "{:.4f}"),
            ("Worst / best language", "max_over_min", "{:.2f}x"), ("Gini", "gini", "{:.4f}")]
    lines = ["| | FANTA 2.6B | BPE 2.6B |", "|---|---|---|"]
    lines += [f"| {name} | {fmt.format(fanta[key])} | {fmt.format(bpe[key])} |" for name, key, fmt in rows]
    return "\n".join(lines)


def language_table(fanta: dict, bpe: dict) -> str:
    """One row per language of FANTA's result, sorted by code; BPE shows '-' where it lacks one."""
    lines = ["| Language | FANTA | BPE |", "|---|---|---|"]
    for lang in sorted(fanta["languages"]):
        b = bpe["languages"].get(lang)
        lines.append(f"| {lang} | {fanta['languages'][lang]['bits_per_byte']:.3f} | {'-' if b is None else format(b['bits_per_byte'], '.3f')} |")
    return "\n".join(lines)


def render(template: str, values: dict[str, str], allow_missing: bool = False) -> str:
    missing = sorted({m for m in PLACEHOLDER.findall(template) if m not in values})
    if missing and not allow_missing:
        raise ValueError(f"unfilled placeholders: {', '.join(missing)}")
    return PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), m.group(0))), template)


def main() -> None:
    p = argparse.ArgumentParser(description="Fill model_card_template.md.")
    p.add_argument("--fanta", required=True, help="Combined FANTA bits/byte JSON.")
    p.add_argument("--bpe", required=True, help="Combined BPE bits/byte JSON.")
    p.add_argument("--values", required=True, help="JSON mapping placeholder names to text.")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-missing", action="store_true", help="Leave unfilled placeholders (drafts only).")
    args = p.parse_args()
    fanta, bpe = json.load(open(args.fanta)), json.load(open(args.bpe))
    values = {"BPB_SUMMARY_TABLE": summary_table(fanta, bpe), "BPB_LANGUAGE_TABLE": language_table(fanta, bpe),
              "N_LANGUAGES": str(len(fanta["languages"])), **json.load(open(args.values))}
    with open(args.out, "w") as f:
        f.write(render(open(TEMPLATE).read(), values, args.allow_missing))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
