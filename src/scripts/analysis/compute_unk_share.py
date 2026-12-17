"""Per-language share of BOUQuET test text that an HF tokenizer's [UNK] token swallows."""

import argparse
import json
from typing import Any, Iterable

from systems.tokenization.hf_frontier import model

# The only thesis tokenizers that can emit an unknown token; the others are byte-fallback, byte-level or character-level.
DEFAULT_REPOS = ("xlm-roberta-base", "bert-base-multilingual-cased")

HF_REPO_ID = ",".join(DEFAULT_REPOS)
EVAL_DATA_SOURCE = "bouquet_test"


def unk_share_by_language(wrapped: "model.HFFrontierTokenizer", texts_by_lang: dict[str, Iterable[str]]) -> dict[str, dict[str, int]]:
    """Return {lang: {tokens, tokens_unk, bytes, bytes_unk}} from the wrapper's unknown-token counters, reset per language."""
    out: dict[str, dict[str, int]] = {}
    for lang, texts in texts_by_lang.items():
        wrapped.unk_stats.reset()
        for text in texts:
            wrapped.induce_spans(text)
        st = wrapped.unk_stats
        out[lang] = {"tokens": st.tokens, "tokens_unk": st.tokens_unk, "bytes": st.bytes, "bytes_unk": st.bytes_unk}
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Per-language share of text that an HF tokenizer turns into [UNK].")
    p.add_argument("--output", required=True)
    p.add_argument("--languages-file", default=None, help="Keep only the language codes listed in this file.")
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    from common.data.sources import oldi_data

    loader = oldi_data.load_bouquet_test if EVAL_DATA_SOURCE == "bouquet_test" else oldi_data.load_bouquet_dev
    groups = loader("all")
    if args.languages_file:
        from common.data.languages import lang_codes

        keep = set(lang_codes.read_keyset(args.languages_file))
        groups = [g2 for g2 in ({lang: text for lang, text in g.items() if lang in keep} for g in groups) if g2]
    langs = sorted({lang for g in groups for lang in g})
    texts = {lang: [g[lang] for g in groups if g.get(lang)] for lang in langs}
    result: dict[str, Any] = {"_meta": {"data_source": EVAL_DATA_SOURCE, "groups": len(groups), "languages": len(langs),
                                        "definition": "bytes_unk/bytes = share of text bytes covered by an unknown token; tokens_unk/tokens likewise for tokens"}}
    for repo in [r.strip() for r in HF_REPO_ID.split(",") if r.strip()]:
        wrapped = model.HFFrontierTokenizer.load(repo, trust_remote_code=True)
        result[repo] = unk_share_by_language(wrapped, texts)
        total = sum(v["bytes"] for v in result[repo].values()) or 1
        print(f"{repo}: {100 * sum(v['bytes_unk'] for v in result[repo].values()) / total:.2f}% of bytes under an unknown token")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print(f"wrote {args.output}")
    return result


if __name__ == "__main__":
    main()
