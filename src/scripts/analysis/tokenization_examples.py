"""Side-by-side BPE and FANTA tokenizations of FLORES+ devtest sentences for the thesis."""

import argparse
import bisect
import json
import os
import statistics

from tokenizers import Tokenizer

from common.data.sources import oldi_data
from common.eval import mix_heldout
from systems.tokenization.bpe import model as bpe_model
from systems.tokenization.fanta import induction, inference

SEP = "\\textrm{\\,{\\color{gray}|}\\,}\\allowbreak{}"  # \textrm: the bar comes from the main font even inside a script font
TEX_SPECIAL = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}

SPLIT = "devtest"
OUT_DIR = "output/figures/tokenization_examples"


def load_systems(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    fanta = inference.load_checkpoint(args.fanta_ckpt, device=args.device)
    vocab = mix_heldout.load_vocab_bytes(args.fanta_vocab)
    bpe = bpe_model.BPEModel(Tokenizer.from_file(args.bpe))
    return fanta, vocab, bpe


def spans_fanta(model, text: str) -> list[bytes]:  # type: ignore[no-untyped-def]
    return induction.induce_spans(model, text.encode("utf-8"), next(model.parameters()).device.type)


EN = "eng_Latn"
FONT_MACROS = {"Taml": "\\tamilfont", "Khmr": "\\khmerfont", "Jpan": "\\jpfont", "Hans": "\\zhfont", "Arab": "\\arabicfont"}  # defined in the thesis preamble (fontspec); other scripts use the main font
NAMES = {"eng_Latn": "English", "deu_Latn": "German", "jpn_Jpan": "Japanese", "cmn_Hans": "Chinese", "tam_Taml": "Tamil", "khm_Khmr": "Khmer", "tur_Latn": "Turkish", "vie_Latn": "Vietnamese", "fin_Latn": "Finnish", "quy_Latn": "Quechua", "tel_Telu": "Telugu", "mal_Mlym": "Malayalam", "sin_Sinh": "Sinhala", "ory_Orya": "Odia", "azb_Arab": "South Azerbaijani", "ekk_Latn": "Estonian", "ukr_Cyrl": "Ukrainian", "nld_Latn": "Dutch"}


def load_flores(split: str) -> list[dict[str, str]]:
    """All FLORES+ languages of the split keyed by full stem, inner-joined across languages."""
    return oldi_data.load_flores_plus(split=split, langs="all", workers=8)


def corpus_ratio(groups: list[dict[str, str]], lang: str, fanta, bpe) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    nb = nf = 0
    for g in groups:
        nb += len(bpe.encode_spans(g[lang]))
        nf += len(spans_fanta(fanta, g[lang]))
    return nb / nf, nb, nf


def cmd_rank(args: argparse.Namespace) -> None:
    fanta, _, bpe = load_systems(args)
    groups = load_flores(SPLIT)
    rows = []
    for lang in sorted(groups[0]):
        r, nb, nf = corpus_ratio(groups, lang, fanta, bpe)
        rows.append((r, lang, nb, nf, len(groups)))
    rows.sort(reverse=True)
    print("ratio BPE/FANTA tokens, language, BPE tokens, FANTA tokens, sentences")
    for r, lang, nb, nf, n in rows:
        print(f"{r:5.2f}  {lang:10s} {nb:7d} {nf:7d} {n:5d}")
    with open(os.path.join(OUT_DIR, "example_ranking.json"), "w", encoding="utf-8") as f:
        json.dump([{"lang": l, "ratio": r, "bpe_tokens": b, "fanta_tokens": fa, "sentences": n} for r, l, b, fa, n in rows], f, indent=1)


def tex_escape(s: str) -> str:
    return "".join(TEX_SPECIAL.get(c, c) for c in s)


def display_pieces(spans: list[bytes], vocab: set[bytes] | None) -> list[tuple[str, bool]]:
    """(text, is_oov) per span for drawing; cuts inside a UTF-8 character move to the next character boundary."""
    text = b"".join(spans).decode("utf-8", errors="replace")
    starts, off = [], 0
    for ch in text:
        starts.append(off)
        off += len(ch.encode("utf-8"))
    starts.append(off)

    def snap(byte_off: int) -> int:
        return bisect.bisect_left(starts, byte_off)

    pieces, pos = [], 0
    for sp in spans:
        a, b = snap(pos), snap(pos + len(sp))
        pos += len(sp)
        if b > a:
            pieces.append((text[a:b], vocab is not None and sp not in vocab))
    return pieces


SEP_INSIDE = SEP.replace("color{gray}", "color{red}")  # a cut inside a character: the tokenizer works on bytes


def draw_spans(spans: list[bytes], vocab: set[bytes] | None) -> list[tuple[str, bool, bool]]:
    """(text, is_oov, cut_after_is_inside_a_character) per real span; a character belongs to the span holding its first byte."""
    data = b"".join(spans)
    text = data.decode("utf-8", errors="replace")
    starts, off = [], 0
    for ch in text:
        starts.append(off)
        off += len(ch.encode("utf-8"))
    starts.append(off)
    start_set = set(starts)
    out, pos = [], 0
    for sp in spans:
        a, b = bisect.bisect_left(starts, pos), bisect.bisect_left(starts, pos + len(sp))
        pos += len(sp)
        out.append((text[a:b], vocab is not None and sp not in vocab, pos < len(data) and pos not in start_set))
    return out


def render(spans: list[bytes], vocab: set[bytes] | None, lang: str = EN) -> str:
    cell = ""
    for i, (text, oov, inside) in enumerate(draw_spans(spans, vocab)):
        t = tex_escape(text).replace(" ", "\\textup{\\textrm{\\textvisiblespace}}")
        cell += (f"\\textit{{{t}}}" if oov and t else t) + ((SEP_INSIDE if inside else SEP) if i < len(spans) - 1 else "")
    font = FONT_MACROS.get(lang.split("_")[-1])
    return f"{{{font} {cell}}}" if font else cell


TABULAR_HEAD = "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{\\linewidth}@{}}\n\\toprule\n"


def block(name: str, n_bpe: int, bpe_cell: str, n_fanta: int, fanta_cell: str, gloss: str | None = None) -> str:
    """One language: a heading line, then per tokenizer a label line above its tokenization."""
    label = lambda tok, n: f"\\textsf{{{tok}}}\\quad{{\\color{{gray}}{n} tokens}}"  # noqa: E731
    gl = f"{{\\color{{gray}}``{tex_escape(gloss)}''}} \\\\[2pt]\n" if gloss else ""
    return (f"\\textbf{{{name}}} \\\\[2pt]\n{gl}{label('BPE', n_bpe)} \\\\\n{bpe_cell} \\\\\n\\midrule\n"
            f"{label('FANTa', n_fanta)} \\\\\n{fanta_cell} \\\\\n")


def intra_word_cuts(pieces: list[tuple[str, bool]]) -> int:
    """Cuts between two letters of one word, where a morpheme boundary can show."""
    return sum(1 for (a, _), (b, _) in zip(pieces, pieces[1:]) if a and b and a[-1].isalnum() and b[0].isalnum())


def interior_intra_cuts(pieces: list[tuple[str, bool]]) -> tuple[int, int]:
    """Return (in-word cuts in words not followed by a sentence-final mark, in-word cuts in words that are)."""
    groups, cur = [], [0]
    for k, ((a, _), (b, _)) in enumerate(zip(pieces, pieces[1:])):
        if a and b and a[-1].isalnum() and b[0].isalnum():
            cur.append(k + 1)
        else:
            groups.append(cur)
            cur = [k + 1]
    groups.append(cur)
    clean = pre_final = 0
    for g in groups:
        nxt = g[-1] + 1
        if nxt < len(pieces) and pieces[nxt][0][:1] in ".!?":
            pre_final += len(g) - 1
        else:
            clean += len(g) - 1
    return clean, pre_final


def cmd_candidates(args: argparse.Namespace) -> None:
    """Print candidate sentences per language for choosing examples by eye."""
    fanta, vocab, bpe = load_systems(args)
    groups = load_flores(SPLIT)
    for lang in args.langs or sorted(k for k in groups[0] if k != EN):
        rows = []
        if lang not in groups[0]:
            print(f"\n===== {lang}: not in {SPLIT}, skipped")
            continue
        for i, g in enumerate(groups):
            text = g[lang]
            if not args.min_chars <= len(text) <= args.max_chars:
                continue
            sb, sf = bpe.encode_spans(text), spans_fanta(fanta, text)
            pieces = display_pieces(sf, vocab)
            if args.char_aligned and any(inside for _, _, inside in draw_spans(sf, None)):
                continue
            intra = intra_word_cuts(pieces)
            if args.interior_only:
                intra, in_last = interior_intra_cuts(pieces)
                if in_last:
                    continue
            rows.append((len(sb) / len(sf), i, len(sb), len(sf), intra, sum(o for _, o in pieces), pieces, sb))
        if args.mode == "balanced":
            rows = [r for r in rows if r[4] >= args.min_intra and r[5] <= args.max_oov_share * r[3] and r[0] >= args.min_ratio]
            rows.sort(key=(lambda r: (-r[4], -r[0])) if args.sort == "intra" else (lambda r: (-r[0], r[5])))
        elif args.mode == "good":
            rows = [r for r in rows if r[4] >= args.min_intra]
            rows.sort(key=lambda r: (-r[0], r[5]))
        else:
            rows.sort(key=lambda r: r[0])
        print(f"\n===== {lang} ({args.mode}), {len(rows)} sentences pass the filters")
        for ratio, i, nb, nf, intra, noov, pieces, sb in rows[: args.top]:
            fan = " | ".join(("*" + t + "*") if o else t for t, o in pieces)
            print(f"--- id {i}: BPE {nb} vs FANTA {nf} ({ratio:.2f}x), {intra} cuts inside words, {noov} spelled spans\n  en:    {groups[i][EN]}\n  FANTA: {fan}")


def cmd_selected(args: argparse.Namespace) -> None:
    """Write one table of hand-picked sentences (--ids lang=sentence_id)."""
    fanta, vocab, bpe = load_systems(args)
    groups = load_flores(SPLIT)
    items = [(k, int(v)) for k, v in (s.split("=") for s in args.ids)]
    blocks, record = [], []
    for lang, i in items:
        text = groups[i][lang]
        sb, sf = bpe.encode_spans(text), spans_fanta(fanta, text)
        blocks.append(block(NAMES.get(lang) or tex_escape(lang), len(sb), render(sb, None, lang), len(sf), render(sf, vocab, lang), gloss=groups[i][EN]))
        record.append({"lang": lang, "sentence_index": i, "text": text, "english": groups[i][EN], "n_bpe": len(sb), "n_fanta": len(sf),
                       "fanta": [s.decode("utf-8", "replace") for s in sf], "bpe": [s.decode("utf-8", "replace") for s in sb],
                       "fanta_oov": [s.decode("utf-8", "replace") for s in sf if s not in vocab]})
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"tokenization_{args.name}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    body = TABULAR_HEAD + "\\specialrule{0.1em}{\\aboverulesep}{\\belowrulesep}\n".join(blocks) + "\\bottomrule\n\\end{tabular}\n"
    with open(os.path.join(OUT_DIR, f"fig_tokenization_{args.name}_body.tex"), "w", encoding="utf-8") as f:
        f.write(body)
    for r in record:
        print(f"  {r['lang']} id {r['sentence_index']}: BPE {r['n_bpe']} vs FANTA {r['n_fanta']} tokens ({r['n_bpe'] / r['n_fanta']:.2f}x), {len(r['fanta_oov'])} spelled spans")
    print(f"wrote {OUT_DIR}/fig_tokenization_{args.name}_body.tex and tokenization_{args.name}.json")


def cmd_example(args: argparse.Namespace) -> None:
    fanta, vocab, bpe = load_systems(args)
    langs = list(dict.fromkeys([EN, *args.langs]))
    groups = load_flores(SPLIT)
    missing = [l for l in langs if l not in groups[0]]
    if missing:
        raise SystemExit(f"not in FLORES+ {SPLIT}: {missing}; run `rank` for the available stems")
    ratios = {l: corpus_ratio(groups, l, fanta, bpe)[0] for l in langs}
    candidates = [i for i, g in enumerate(groups) if args.min_chars <= len(g[EN]) <= args.max_chars]
    if args.sentence_id is not None:
        best = args.sentence_id
    else:
        def score(i: int) -> float:
            g = groups[i]
            return sum(abs(len(bpe.encode_spans(g[l])) / len(spans_fanta(fanta, g[l])) - ratios[l]) for l in langs)

        best = min(candidates, key=score)
    g = groups[best]
    record, rows = {"sentence_index": best, "corpus_ratio": ratios, "languages": {}}, []
    for lang in langs:
        sb, sf = bpe.encode_spans(g[lang]), spans_fanta(fanta, g[lang])
        record["languages"][lang] = {"text": g[lang], "bpe": [s.decode("utf-8", "replace") for s in sb], "fanta": [s.decode("utf-8", "replace") for s in sf],
                                     "fanta_oov": [s.decode("utf-8", "replace") for s in sf if s not in vocab], "n_bpe": len(sb), "n_fanta": len(sf)}
        rows.append((lang, block(NAMES.get(lang) or tex_escape(lang), len(sb), render(sb, None, lang), len(sf), render(sf, vocab, lang))))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "tokenization_examples.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    for part, keep in (("latin", lambda l: l.endswith("_Latn")), ("other", lambda l: not l.endswith("_Latn"))):
        blocks = [b for l, b in rows if keep(l)]
        if blocks:
            body = TABULAR_HEAD + "\\specialrule{0.1em}{\\aboverulesep}{\\belowrulesep}\n".join(blocks) + "\\bottomrule\n\\end{tabular}\n"
            with open(os.path.join(OUT_DIR, f"fig_tokenization_examples_{part}_body.tex"), "w", encoding="utf-8") as f:
                f.write(body)
    print(f"sentence {best} (en: {len(g[EN])} chars); median corpus ratio {statistics.median(ratios.values()):.2f}")
    for lang in langs:
        r = record["languages"][lang]
        print(f"  {lang}: BPE {r['n_bpe']} vs FANTA {r['n_fanta']} tokens ({r['n_bpe'] / r['n_fanta']:.2f}x); corpus ratio {ratios[lang]:.2f}")
    print(f"wrote {OUT_DIR}/tokenization_examples.json and fig_tokenization_examples_{{latin,other}}_body.tex")


def main() -> None:
    p = argparse.ArgumentParser(description="Side-by-side BPE and FANTA tokenizations of FLORES+ sentences.")
    p.add_argument("command", choices=("rank", "example", "candidates", "selected"))
    p.add_argument("--fanta-ckpt", required=True)
    p.add_argument("--fanta-vocab", required=True)
    p.add_argument("--bpe", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--langs", nargs="+", default=[], help="Candidates default to every FLORES+ language except English.")
    p.add_argument("--sentence-id", type=int, default=None)
    p.add_argument("--min-chars", type=int, default=70)
    p.add_argument("--max-chars", type=int, default=120)
    p.add_argument("--mode", choices=("good", "poor", "balanced"), default="good", help="Which candidate sentences to prefer.")
    p.add_argument("--min-intra", type=int, default=3, help="Minimum cuts inside words (modes good and balanced).")
    p.add_argument("--max-oov-share", type=float, default=0.25, help="Largest share of spelled FANTA spans (mode balanced).")
    p.add_argument("--sort", choices=("intra", "ratio"), default="intra", help="Ranking in mode balanced.")
    p.add_argument("--min-ratio", type=float, default=1.3, help="Smallest BPE/FANTA token ratio (mode balanced).")
    p.add_argument("--interior-only", action="store_true", help="Drop sentences that cut a word before . ! or ?, and count only other cuts.")
    p.add_argument("--char-aligned", action="store_true", help="Drop sentences with a FANTA cut inside a UTF-8 character.")
    p.add_argument("--top", type=int, default=8, help="Candidates per language.")
    p.add_argument("--ids", nargs="+", default=[], help="lang=sentence_id pairs for `selected`, in table order.")
    p.add_argument("--name", default="selected", help="Output name for `selected`.")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    {"rank": cmd_rank, "example": cmd_example, "candidates": cmd_candidates, "selected": cmd_selected}[args.command](args)


if __name__ == "__main__":
    main()
