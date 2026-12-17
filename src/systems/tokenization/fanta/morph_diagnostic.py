"""Diagnostic of how well boundary probabilities rank held-out morpheme boundaries."""

import argparse
import json
import math
import statistics
import sys

import torch

from systems.tokenization.fanta import induction
from systems.tokenization.fanta.model import MantaModel
from systems.tokenization.fanta import morph_loss

GoldWordsByLang = morph_loss.GoldWordsByLang
# One word: probabilities, candidate offsets, gold offsets, hard-cut offsets.
WordRecord = tuple[list[float], list[int], set[int], set[int]]

_DOC_WORDS = 16
_BATCH = 64


def _average_ranks(values: list[float]) -> list[float]:
    """Returns the 1-based descending rank of each value, with ties averaged."""
    return [1 + sum(v > x for v in values) + (sum(v == x for v in values) - 1) / 2 for x in values]


def chance_mrr(n: int, g: int) -> float:
    """Expected reciprocal rank of the best gold candidate under random ranking."""
    total = math.comb(n, g)
    return sum(math.comb(n - r, g - 1) / total / r for r in range(1, n - g + 2))


def word_ranking(p_cand: list[float], is_gold: list[bool]) -> dict[str, float | None]:
    """Returns top-1, reciprocal rank and AUROC of one word, with chance levels."""
    n, g = len(p_cand), sum(is_gold)
    ranks = _average_ranks(p_cand)
    best = min(r for r, y in zip(ranks, is_gold) if y)
    top = max(p_cand)
    tied = [y for x, y in zip(p_cand, is_gold) if x == top]
    gold_p = [x for x, y in zip(p_cand, is_gold) if y]
    other_p = [x for x, y in zip(p_cand, is_gold) if not y]
    auroc = None
    if other_p:
        wins = sum((a > b) + 0.5 * (a == b) for a in gold_p for b in other_p)
        auroc = wins / (len(gold_p) * len(other_p))
    return {
        "top1": sum(tied) / len(tied), "top1_chance": g / n,
        "mrr": 1.0 / best, "mrr_chance": chance_mrr(n, g),
        "auroc": auroc, "auroc_chance": 0.5 if other_p else None,
    }


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def summarize_words(records: list[WordRecord]) -> dict:
    """Summarizes ranking, hard cuts and probability mass for one language."""
    rank_keys = ("top1", "top1_chance", "mrr", "mrr_chance", "auroc", "auroc_chance")
    ranks = [word_ranking([p[t] for t in cand], [t in gold for t in cand]) for p, cand, gold, _ in records]
    n_gold = sum(len(g) for _, _, g, _ in records)
    n_cut = sum(len(c) for _, _, _, c in records)
    tp = sum(len(g & c) for _, _, g, c in records)
    cand_mass = [sum(p[t] for t in cand) for p, cand, _, _ in records]
    max_p = [max(p[t] for t in cand) for p, cand, _, _ in records]
    p_gold = [p[t] for p, _, g, _ in records for t in g]
    p_other = [p[t] for p, cand, g, _ in records for t in cand if t not in g]
    n = len(records)
    return {
        "n_words": n,
        "ranking": {k: _mean([r[k] for r in ranks if r[k] is not None]) for k in rank_keys},
        "hard_cut": {
            "recall": tp / n_gold if n_gold else None,
            "precision": tp / n_cut if n_cut else None,
            "share_words_cut": sum(bool(c) for *_, c in records) / n,
            "cuts_per_word": n_cut / n,
            "gold_per_word": n_gold / n,
        },
        "mass": {
            "mass_in_word_mean": _mean(cand_mass),
            "expected_gold_per_word": n_gold / n,
            "max_p_mean": _mean(max_p), "max_p_median": statistics.median(max_p), "max_p_p90": _pct(max_p, 0.9),
            "p_at_gold_mean": _mean(p_gold), "p_at_other_mean": _mean(p_other),
        },
    }


def _records_from_batch(docs, out_p, boundaries) -> list[WordRecord]:
    """Runs one forward pass and returns one record per word."""
    records = []
    for i, doc in enumerate(docs):
        start = 0
        for word, offs in doc:
            raw = word.encode("utf-8")
            cand = [o for o in range(1, len(raw)) if (raw[o] & 0xC0) != 0x80]
            cuts = {o for o in range(1, len(raw)) if boundaries[i][start + o - 1] == 1}
            records.append(([float(out_p[i, start + o]) for o in range(len(raw))], cand, set(offs), cuts))
            start += len(raw) + 1
    return records


@torch.no_grad()
def _collect(model: MantaModel, docs_list, device) -> list[WordRecord]:
    records: list[WordRecord] = []
    was_training = model.training
    model.eval()
    for s in range(0, len(docs_list), _BATCH):
        docs = docs_list[s : s + _BATCH]
        byte_ids, lengths, *_ = morph_loss.build_batch(docs, device)
        out = model(byte_ids, lengths)
        bounds = induction.boundaries_from_assignment(out.assignment, lengths)
        records += _records_from_batch(docs, out.frontier_prob.cpu(), bounds)
    model.train(was_training)
    return records


def _usable(words) -> list[tuple[str, list[int]]]:
    """Returns the gold words whose morphs concatenate to the word."""
    return [(w, o) for w, (m, _s) in words.items() if (o := morph_loss.gold_boundary_offsets(w, m))]


def diagnose(model: MantaModel, eval_gold: GoldWordsByLang, device, max_words: int = 0) -> dict:
    """Runs the diagnostic on held-out words, both isolated and in context."""
    gold = morph_loss.cap_words(eval_gold, max_words) if max_words else eval_gold
    result: dict = {"isolated": {"per_language": {}}, "context": {"per_language": {}}}
    for lang, words in sorted(gold.items()):
        items = _usable(words)
        if not items:
            continue
        iso = _collect(model, [[it] for it in items], device)
        ctx = _collect(model, [items[i : i + _DOC_WORDS] for i in range(0, len(items), _DOC_WORDS)], device)
        result["isolated"]["per_language"][lang] = summarize_words(iso)
        result["context"]["per_language"][lang] = summarize_words(ctx)
    for mode in ("isolated", "context"):
        result[mode]["mean"] = mean_over_languages(result[mode]["per_language"])
    return result


def mean_over_languages(per_lang: dict[str, dict]) -> dict:
    """Macro mean over languages of every numeric value."""

    def _agg(vals):
        if all(isinstance(v, dict) for v in vals):
            return {k: _agg([v[k] for v in vals]) for k in vals[0]}
        nums = [v for v in vals if v is not None]
        return sum(nums) / len(nums) if nums else None

    return _agg(list(per_lang.values())) if per_lang else {}


_COLS = (
    ("top1", "ranking", "top1"), ("chance", "ranking", "top1_chance"), ("mrr", "ranking", "mrr"),
    ("auroc", "ranking", "auroc"), ("cut_rec", "hard_cut", "recall"), ("cut_prec", "hard_cut", "precision"),
    ("cut_wds", "hard_cut", "share_words_cut"), ("cuts/w", "hard_cut", "cuts_per_word"),
    ("gold/w", "hard_cut", "gold_per_word"), ("mass/w", "mass", "mass_in_word_mean"),
    ("maxp_med", "mass", "max_p_median"), ("p_gold", "mass", "p_at_gold_mean"), ("p_other", "mass", "p_at_other_mean"),
)


def _fmt(x) -> str:
    return "  n/a" if x is None else f"{x:.3f}"


def summary_table(rows: dict[str, dict], mode: str = "isolated") -> str:
    """Returns a table with one line per label for the given mode."""
    head = f"{'label':<28}" + "".join(f"{c[0]:>9}" for c in _COLS)
    lines = [head]
    for label, diag in rows.items():
        m = diag[mode]["mean"]
        lines.append(f"{label[:27]:<28}" + "".join(f"{_fmt(m[a][b]):>9}" for _, a, b in _COLS))
    return "\n".join(lines)


def main_table(diag: dict) -> str:
    """Returns the table of one diagnostic with isolated and context rows."""
    return "\n".join(f"[{m}]\n{summary_table({'mean': diag}, m)}" for m in ("isolated", "context"))


def main(argv: list[str] | None = None) -> str:
    """Compares diagnostic JSON files written by `morph_loss --diagnostic --output`."""
    ap = argparse.ArgumentParser(description="Compare diagnostic JSONs written by morph_loss --diagnostic.")
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    rows = {}
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            for label, payload in json.load(f).items():
                rows[label] = payload["diagnostic"]
    text = "\n".join(f"[{mode}]\n{summary_table(rows, mode)}\n" for mode in ("isolated", "context"))
    print(text)
    return text


if __name__ == "__main__":
    main(sys.argv[1:])
