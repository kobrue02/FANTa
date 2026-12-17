"""Optional morphological-boundary loss for FANTA with a held-out split of the gold data."""

import argparse
import dataclasses
import functools
import gzip
import hashlib
import json
import os
import random
import unicodedata
from collections import Counter

import numpy as np
import torch

from common.eval import morphology
from common.data.morphology import gold as prepare_morphology_gold
from systems.tokenization.common import induce
from systems.tokenization.fanta.model import MantaModel

GoldWordsByLang = morphology.GoldWordsByLang

_MORPH_FIELDS = (
    "lambda_morph", "morph_holdout_frac", "morph_holdout_langs", "morph_every",
    "morph_words_per_doc", "morph_docs_per_step",
)
# Left out of configs when at default, so default runs stay byte-identical.
_CONTEXT_DEFAULTS = {"morph_mode": "pseudo", "morph_context_weight": 0.5, "morph_context_max_words_per_lang": 0}
_MORPH_FIELDS += tuple(_CONTEXT_DEFAULTS)
_MODES = ("pseudo", "context", "both")
_EPS = 1e-8


def config_dict(cfg) -> dict:
    """Config as a dict, omitting unused morph fields so that old checkpoints and configs stay identical."""
    d = dataclasses.asdict(cfg)
    if cfg.lambda_morph == 0.0:
        for k in _MORPH_FIELDS:
            d.pop(k, None)
    for k, default in _CONTEXT_DEFAULTS.items():
        if d.get(k) == default:
            d.pop(k, None)
    return d


HELDOUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "data", "keysets", "morph_heldout_words.json.gz")


@functools.lru_cache(maxsize=None)
def heldout_words() -> dict[str, frozenset[str]]:
    """Returns the fixed held-out gold words per language."""
    with gzip.open(HELDOUT_FILE, "rt", encoding="utf-8") as f:
        return {lang: frozenset(words) for lang, words in json.load(f).items()}


def split_gold(gold: GoldWordsByLang, holdout_langs: list[str] | None = None) -> tuple[GoldWordsByLang, GoldWordsByLang]:
    """Splits gold into disjoint (train, eval) sets; holdout_langs go entirely to eval."""
    holdout_langs = holdout_langs or []
    unknown = set(holdout_langs) - set(gold)
    if unknown:
        raise ValueError(f"morph_holdout_langs {sorted(unknown)} not in gold data {sorted(gold)}")
    heldout = {} if holdout_langs else heldout_words()
    train: GoldWordsByLang = {}
    held: GoldWordsByLang = {}
    for lang, words in gold.items():
        if holdout_langs:
            (held if lang in holdout_langs else train)[lang] = dict(words)
            continue
        if lang not in heldout:
            raise ValueError(f"no held-out word list for gold language {lang!r}; the list covers {sorted(heldout)}")
        held_words = {w: v for w, v in words.items() if w in heldout[lang]}
        train_words = {w: v for w, v in words.items() if w not in held_words}
        if held_words:
            held[lang] = held_words
        if train_words:
            train[lang] = train_words
    return train, held


def assert_disjoint(train: GoldWordsByLang, held: GoldWordsByLang) -> None:
    """Raises ValueError if a word is both a training target and held out."""
    for lang, words in held.items():
        both = set(words) & set(train.get(lang, {}))
        if both:
            raise ValueError(f"held-out gold words leak into the training targets for {lang!r}: {sorted(both)[:5]}")


def heldout_digest(held: GoldWordsByLang) -> str:
    """Hash of the held-out set, for provenance."""
    h = hashlib.sha256()
    for lang in sorted(held):
        for word in sorted(held[lang]):
            h.update(f"{lang}\x00{word}\n".encode("utf-8"))
    return h.hexdigest()


def cap_words(gold: GoldWordsByLang, max_per_lang: int) -> GoldWordsByLang:
    """Keeps the first max_per_lang words per language in sha1 order, so every eval sees the same words."""
    out: GoldWordsByLang = {}
    for lang, words in gold.items():
        keys = sorted(words, key=lambda w: hashlib.sha1(f"{lang}\x00{w}".encode("utf-8")).digest())
        out[lang] = {w: words[w] for w in (keys[:max_per_lang] if max_per_lang else keys)}
    return out


def gold_boundary_offsets(word: str, morphs: list[str]) -> list[int] | None:
    """Returns the byte offsets where morphs start, or None if unusable."""
    if len(morphs) < 2 or "".join(morphs) != word:
        return None
    offsets, pos = [], 0
    for m in morphs[:-1]:
        pos += len(m.encode("utf-8"))
        offsets.append(pos)
    return offsets


def build_batch(
    docs: list[list[tuple[str, list[int]]]], device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds padded byte batches and masks from documents of (word, gold_offsets)."""
    rows = []
    wid = 0
    for doc in docs:
        data, gold, cand, ids = bytearray(), [], [], []
        for word, offs in doc:
            if data:
                data.append(32)
                gold.append(False), cand.append(False), ids.append(-1)
            raw = word.encode("utf-8")
            offs_set = set(offs)
            for i, b in enumerate(raw):
                gold.append(i in offs_set)
                cand.append(i > 0 and (b & 0xC0) != 0x80)
                ids.append(wid)
            data.extend(raw)
            wid += 1
        rows.append((data, gold, cand, ids))
    T = max(len(r[0]) for r in rows)
    B = len(rows)
    byte_ids = torch.zeros(B, T, dtype=torch.long)
    gold_m = torch.zeros(B, T, dtype=torch.bool)
    cand_m = torch.zeros(B, T, dtype=torch.bool)
    word_id = torch.full((B, T), -1, dtype=torch.long)
    for i, (data, gold, cand, ids) in enumerate(rows):
        n = len(data)
        byte_ids[i, :n] = torch.tensor(list(data))
        gold_m[i, :n], cand_m[i, :n], word_id[i, :n] = torch.tensor(gold), torch.tensor(cand), torch.tensor(ids)
    lengths = torch.tensor([len(r[0]) for r in rows], dtype=torch.long)
    return (byte_ids.to(device), lengths.to(device), gold_m.to(device), cand_m.to(device), word_id.to(device))


def _gold_nll(p: torch.Tensor, cand_mask: torch.Tensor, word_id: torch.Tensor) -> torch.Tensor:
    """Negative log share of each position within its word's candidate mass."""
    flat_id = word_id.reshape(-1)
    use = cand_mask.reshape(-1)
    n_words = int(word_id.max().item()) + 1
    denom = torch.zeros(n_words, dtype=p.dtype, device=p.device)
    denom = denom.index_add(0, flat_id[use], p.reshape(-1)[use])
    safe_id = flat_id.clamp_min(0)
    return -(torch.log(p.reshape(-1)) - torch.log(denom[safe_id].clamp_min(_EPS)))


def listwise_boundary_loss(
    frontier_prob: torch.Tensor, gold_mask: torch.Tensor, cand_mask: torch.Tensor, word_id: torch.Tensor
) -> torch.Tensor:
    """Listwise loss on the share of each word's boundary probability at gold positions."""
    B, T = frontier_prob.shape
    p = frontier_prob.clamp_min(_EPS)
    nll = _gold_nll(p, cand_mask, word_id)
    g = (gold_mask & cand_mask).reshape(-1).to(p.dtype)
    nll = (nll * g).reshape(B, T)
    n_gold = g.reshape(B, T).sum(dim=1)
    has = n_gold > 0
    if not bool(has.any()):
        return frontier_prob.sum() * 0.0
    return (nll.sum(dim=1)[has] / n_gold[has]).mean()


def _is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LM"  # letters and combining marks


def _utf8_len(ch: str) -> int:
    o = ord(ch)
    return 1 if o < 0x80 else 2 if o < 0x800 else 3 if o < 0x10000 else 4


def find_words(text: str) -> list[tuple[int, int, str]]:
    """Returns (start byte, end byte, word) for every run of letters and marks."""
    out, pos, start, buf = [], 0, -1, []
    for ch in text:
        if _is_word_char(ch):
            if start < 0:
                start = pos
            buf.append(ch)
        elif start >= 0:
            out.append((start, pos, "".join(buf)))
            start, buf = -1, []
        pos += _utf8_len(ch)
    if start >= 0:
        out.append((start, pos, "".join(buf)))
    return out


def context_boundary_loss(
    frontier_prob: torch.Tensor, gold_mask: torch.Tensor, cand_mask: torch.Tensor, word_id: torch.Tensor,
    row_lang: torch.Tensor,
) -> torch.Tensor:
    """The listwise loss on the main forward pass, averaged per language."""
    if not bool((gold_mask & cand_mask).any()):
        return frontier_prob.sum() * 0.0
    B, T = frontier_prob.shape
    p = frontier_prob.clamp_min(_EPS)
    g = (gold_mask & cand_mask).to(p.dtype)
    nll = (_gold_nll(p, cand_mask, word_id).reshape(B, T) * g).sum(dim=1)
    n_gold = g.sum(dim=1)
    n_lang = int(row_lang.max().item()) + 1
    num = torch.zeros(n_lang, dtype=p.dtype, device=p.device).index_add(0, row_lang, nll)
    den = torch.zeros(n_lang, dtype=p.dtype, device=p.device).index_add(0, row_lang, n_gold)
    has = den > 0
    return (num[has] / den[has]).mean()


class ContextGold:
    """Looks up train gold words as they occur in the training text."""

    def __init__(self, train_gold: GoldWordsByLang, max_words_per_lang: int = 0, max_cache: int = 400_000) -> None:
        from common.data.languages import lang_codes

        self._norm = lang_codes.Normalizer(None)
        self.lookup: dict[str, dict[str, tuple[int, ...]]] = {}
        self.skipped: dict[str, Counter] = {}
        self.unmapped: list[str] = []
        capped = cap_words(train_gold, max_words_per_lang) if max_words_per_lang else train_gold
        for lang in sorted(capped):
            table: dict[str, tuple[int, ...]] = {}
            skip: Counter = Counter()
            for word in sorted(capped[lang]):
                cf = word.casefold()
                offs = gold_boundary_offsets(word, capped[lang][word][0])
                if offs is None:
                    skip["not_concatenating"] += 1
                elif len(cf.encode("utf-8")) != len(word.encode("utf-8")) or len(cf) != len(word):
                    skip["casefold_changes_length"] += 1
                else:
                    table.setdefault(cf, tuple(offs))
            if not table:
                continue
            self.lookup[lang] = table
            self.skipped[lang] = skip
            canon = self._norm.key(lang)
            if canon is None:
                self.unmapped.append(lang)
            elif canon != lang:
                self.lookup.setdefault(canon, table)
        self._row: dict[str, dict | None] = {}
        self._cache: dict[tuple[str, str | bytes], tuple[list, np.ndarray]] = {}
        self._max_cache = max_cache

    def table(self, row_lang: str) -> dict[str, tuple[int, ...]] | None:
        """Returns the lookup for a language, or None."""
        if row_lang not in self._row:
            t = self.lookup.get(row_lang)
            if t is None:
                canon = self._norm.key(row_lang)
                t = self.lookup.get(canon) if canon else None
            self._row[row_lang] = t
        return self._row[row_lang]

    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in sorted(self.lookup.items())}

    def doc_spans(self, row_lang: str, text: str | bytes) -> tuple[list, np.ndarray]:
        """Returns the supervisable words and the word end offsets of a text (memoized)."""
        key = (row_lang, text)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if isinstance(text, bytes):
            try:
                text = text.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
        table = self.table(row_lang) or {}
        spans, ends = [], []
        for s, e, w in find_words(text):
            ends.append(e)
            cf = w.casefold()
            if len(cf) != len(w) or len(cf.encode("utf-8")) != e - s:
                continue  # casefolding changed the length, so offsets would not transfer
            offs = table.get(cf)
            if offs is not None:
                raw = w.encode("utf-8")
                spans.append((s, e, offs, tuple(i for i in range(1, len(raw)) if (raw[i] & 0xC0) != 0x80)))
        if len(self._cache) >= self._max_cache:
            self._cache.clear()
        out = (spans, np.array(ends, dtype=np.int32))
        self._cache[key] = out
        return out

    def build(self, rows: list[tuple[str, str | bytes, int, bool]], T: int):
        """Builds the context-supervision masks for a batch, skipping words cut by truncation."""
        gold_i, cand_i, cand_w, lang_ids = [], [], [], []
        ids: dict[str, int] = {}
        row_lang, sup, det, wid = [], 0, 0, 0
        sup_langs: set[str] = set()
        for r, (lang, text, n_bytes, trunc) in enumerate(rows):
            row_lang.append(ids.setdefault(lang, len(ids)))
            spans, ends = self.doc_spans(lang, text)
            det += int((ends < n_bytes).sum() if trunc else (ends <= n_bytes).sum())
            for s, e, offs, cands in spans:
                if e > n_bytes or (trunc and e == n_bytes):
                    continue
                base = r * T + s
                gold_i.extend(base + o for o in offs)
                cand_i.extend(base + c for c in cands)
                cand_w.extend([wid] * len(cands))
                wid += 1
                sup += 1
                sup_langs.add(lang)
        B = len(rows)
        gold = torch.zeros(B * T, dtype=torch.bool)
        cand = torch.zeros(B * T, dtype=torch.bool)
        word = torch.full((B * T,), -1, dtype=torch.long)
        if cand_i:
            ci = torch.tensor(cand_i)
            cand[ci] = True
            word[ci] = torch.tensor(cand_w)
            gold[torch.tensor(gold_i)] = True
        return gold.view(B, T), cand.view(B, T), word.view(B, T), torch.tensor(row_lang, dtype=torch.long), sup, det, len(sup_langs)

    def coverage_sample(self, texts_by_lang: dict[str, list], n_docs: int = 50, seed: int = 0) -> dict:
        """Share of lookup words seen in a sample of documents, per language."""
        rng = random.Random(seed)
        per: dict[str, tuple[int, int]] = {}
        for lang in sorted(texts_by_lang):
            t = self.table(lang)
            if not t:
                continue
            docs = texts_by_lang[lang]
            docs = rng.sample(docs, n_docs) if len(docs) > n_docs else docs
            seen = set()
            for d in docs:
                txt = d if isinstance(d, str) else d.decode("utf-8", "ignore")
                seen.update(w.casefold() for _, _, w in find_words(txt) if w.casefold() in t)
            per[lang] = (len(seen), len(t))
        tot_seen, tot = sum(a for a, _ in per.values()), sum(b for _, b in per.values())
        return {"share": tot_seen / tot if tot else 0.0, "per_language": per,
                "gold_langs_without_text": sorted(k for k in self.lookup if k not in texts_by_lang)}


class MorphSupervision:
    """Holds the gold split and draws pseudo-document batches from its own RNG."""

    def __init__(self, cfg, gold: GoldWordsByLang, split: tuple[GoldWordsByLang, GoldWordsByLang] | None = None) -> None:
        """Args:
            split: optional (train, held-out) pair that replaces the internal split.
        """
        langs = [x for x in cfg.morph_holdout_langs.split(",") if x]
        train, self.eval_gold = split if split is not None else split_gold(gold, langs)
        assert_disjoint(train, self.eval_gold)
        self.mode = getattr(cfg, "morph_mode", "pseudo")
        if self.mode not in _MODES:
            raise ValueError(f"morph_mode must be one of {_MODES}, got {self.mode!r}")
        self.ctx_weight = float(getattr(cfg, "morph_context_weight", 0.5))
        self.pool: dict[str, list[tuple[str, list[int]]]] = {}
        for lang, words in train.items():
            items = [(w, o) for w, (m, _s) in words.items() if (o := gold_boundary_offsets(w, m))]
            if items:
                self.pool[lang] = items
        if not self.pool and self.mode != "context":
            raise ValueError("lambda_morph > 0 but no trainable gold words (need >= 2 morphs summing to the word)")
        self.context: ContextGold | None = None
        if self.mode != "pseudo":
            self.context = ContextGold(train, int(getattr(cfg, "morph_context_max_words_per_lang", 0)))
            if not self.context.lookup:
                raise ValueError("morph_mode context/both needs train gold words that concatenate and survive casefold")
        self.langs = sorted(self.pool)
        self.every = max(1, cfg.morph_every)
        self.words_per_doc = cfg.morph_words_per_doc
        self.docs_per_step = cfg.morph_docs_per_step
        self.rng = random.Random(cfg.seed + 7919)
        self.max_eval_words = cfg.max_morphology_words

    def active(self, step: int) -> bool:
        return step % self.every == 0

    def step_loss(self, step: int, model: MantaModel, device, output, rows) -> tuple[torch.Tensor, dict]:
        """Returns the morphology loss of one training step and its logging info."""
        gold, cand, wid, row_lang, sup, det, n_langs = self.context.build(rows, output.frontier_prob.shape[1])  # type: ignore[union-attr]
        dev = output.frontier_prob.device
        lc = context_boundary_loss(output.frontier_prob, gold.to(dev), cand.to(dev), wid.to(dev), row_lang.to(dev))
        info = {"context": lc.item(), "words": sup, "detected": det, "langs": n_langs, "pseudo": None}
        if self.mode == "context" or not self.active(step):
            return lc, info
        lp = self.loss(model, device)
        info["pseudo"] = lp.item()
        return (1.0 - self.ctx_weight) * lp + self.ctx_weight * lc, info

    def loss(self, model: MantaModel, device: torch.device | str) -> torch.Tensor:
        """Loss of one extra forward pass on single-language pseudo-documents."""
        docs = []
        for _ in range(self.docs_per_step):
            pool = self.pool[self.rng.choice(self.langs)]
            docs.append(self.rng.choices(pool, k=self.words_per_doc))
        byte_ids, lengths, gold_m, cand_m, word_id = build_batch(docs, device)
        out = model(byte_ids, lengths)
        return listwise_boundary_loss(out.frontier_prob, gold_m, cand_m, word_id)

    def heldout_eval(self, model: MantaModel, device: torch.device | str) -> dict[str, dict]:
        """MED and consistency F1 per language on held-out words."""
        return evaluate_heldout(model, self.eval_gold, device, self.max_eval_words)


def evaluate_heldout(
    model: MantaModel, eval_gold: GoldWordsByLang, device: torch.device | str, max_words: int = 0
) -> dict[str, dict]:
    """Evaluates morphological segmentation on the held-out words."""

    gold = cap_words(eval_gold, max_words) if max_words else eval_gold
    return dict(morphology.evaluate_morphological_segmentation(induce.induce_fn_by_lang(model, device, gold), gold))


def mean_metrics(results: dict[str, dict]) -> dict[str, float]:
    """Macro mean of MED and consistency F1."""
    if not results:
        return {}
    n = len(results)
    return {
        "med": sum(r["med"] for r in results.values()) / n,
        "consistency_f1": sum(r["consistency_f1"] for r in results.values()) / n,
    }


def main(argv: list[str] | None = None) -> dict:
    """Held-out morphology evaluation of a saved checkpoint."""
    from systems.tokenization.fanta import inference

    ap = argparse.ArgumentParser(description="Held-out morphology eval of a saved checkpoint.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--holdout-langs", type=str, default="")
    ap.add_argument("--max-words", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--output", type=str, default="")
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--diagnostic", action="store_true", help="Also write ranking, hard-cut and mass diagnostics.")
    args = ap.parse_args(argv)

    model = inference.load_checkpoint(args.checkpoint, args.device)
    gold = prepare_morphology_gold.load_morphology_gold(args.gold_dir)
    _, held = split_gold(gold, [x for x in args.holdout_langs.split(",") if x])
    per_lang = evaluate_heldout(model, held, args.device, args.max_words)
    mean = mean_metrics(per_lang)
    for lang, m in sorted(per_lang.items()):
        print(f"  {lang} [n={m['n_words']}]: med={m['med']:.3f} consistency_f1={m['consistency_f1']:.3f}")
    print(f"held-out mean over {len(per_lang)} language(s): {mean}")
    payload = {args.label or args.checkpoint: {"morphology_heldout": per_lang, "mean": mean}}
    if args.diagnostic:
        from systems.tokenization.fanta import morph_diagnostic

        diag = morph_diagnostic.diagnose(model, held, args.device, args.max_words)
        payload[args.label or args.checkpoint]["diagnostic"] = diag
        print(morph_diagnostic.main_table(diag))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    main()
