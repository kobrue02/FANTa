"""Select which gold words the morphology comparison scores (held-out by default, `legacy_all` leaks)."""

import hashlib
from typing import Any

HELDOUT, LEGACY_ALL = "heldout", "legacy_all"
PROTOCOLS = (HELDOUT, LEGACY_ALL)
LEGACY_WARNING = "LEGACY: scores ALL gold words, including those a lambda_morph>0 FANTA trained on (LEAK-6)"


def _words_sha256(gold: dict[str, dict]) -> str:
    h = hashlib.sha256()
    for lang in sorted(gold):
        for word in sorted(gold[lang]):
            h.update(f"{lang}\x00{word}\n".encode("utf-8"))
    return h.hexdigest()


def select_gold(gold: dict[str, dict], protocol: str = HELDOUT, holdout_frac: float = 0.2,
                holdout_langs: list[str] | None = None) -> tuple[dict[str, dict], dict[str, Any]]:
    """Return (gold to score, split identity), splitting on the raw keys the sha1 split was trained with."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"morphology protocol {protocol!r} not in {PROTOCOLS}")
    holdout_langs = list(holdout_langs or [])
    n_total = {lang: len(words) for lang, words in gold.items()}
    info: dict[str, Any] = {"protocol": protocol, "holdout_frac": holdout_frac, "holdout_langs": holdout_langs,
                            "holdout_mode": "language" if holdout_langs else "word",
                            "split_rule": "morph_loss.split_gold: the fixed held-out word list (keysets/morph_heldout_words.json.gz); holdout_langs all eval",
                            "n_words_total": n_total}
    if protocol == LEGACY_ALL:
        info.update(warning=LEGACY_WARNING, n_words_scored=dict(n_total), words_sha256=_words_sha256(gold))
        return gold, info
    from systems.tokenization.fanta.morph_loss import split_gold  # Lazy: pulls in torch.

    train, held = split_gold(gold, holdout_langs)
    leaked = [(lang, w) for lang, words in train.items() for w in words if w in held.get(lang, {})]
    if leaked:
        raise AssertionError(f"training gold words in the scored split: {leaked[:5]}")
    info.update(n_words_scored={lang: len(w) for lang, w in held.items()}, n_train_words_excluded=sum(map(len, train.values())),
                languages_without_heldout=sorted(set(gold) - set(held)), words_sha256=_words_sha256(held))
    return held, info


def canonical_gold(gold: dict[str, dict], source_hint: str | None = "bouquet") -> tuple[dict[str, dict], dict[str, Any]]:
    """Re-key gold languages canonically, merging collapsed ones, and report mapped and unmapped keys."""
    from common.data.languages import lang_codes

    norm = lang_codes.Normalizer(source_hint)
    out: dict[str, dict] = {}
    mapped: dict[str, str] = {}
    unmapped: dict[str, str] = {}
    for raw in sorted(gold):
        key = norm.key(raw)
        if key is None:
            unmapped[raw] = norm.resolve(raw).reason or norm.resolve(raw).status
            continue
        mapped[raw] = key
        out.setdefault(key, {}).update(gold[raw])
    return out, {"mapped": mapped, "unmapped": unmapped}


def checkpoint_morph_split(checkpoint_path: str | None) -> dict[str, Any] | None:
    """Return the morph split a FANTA checkpoint was trained with, or None if unavailable."""
    if not checkpoint_path:
        return None
    try:
        import torch

        cfg = torch.load(checkpoint_path, map_location="cpu", weights_only=False).get("config") or {}
    except Exception:  # noqa: BLE001  foreign checkpoint formats have no morph config
        return None
    if not isinstance(cfg, dict) or "morph_holdout_frac" not in cfg:
        return None
    return {"holdout_frac": float(cfg["morph_holdout_frac"]), "lambda_morph": cfg.get("lambda_morph"),
            "holdout_langs": [x for x in str(cfg.get("morph_holdout_langs") or "").split(",") if x]}


def resolve_split(checkpoint_path: str | None, frac: float | None, langs: list[str] | None) -> tuple[float, list[str], str]:
    """Return (frac, langs, source) from explicit flags, else the checkpoint split, else the default."""
    trained = checkpoint_morph_split(checkpoint_path)
    if frac is None and langs is None and trained:
        return trained["holdout_frac"], trained["holdout_langs"], "checkpoint_config"
    if trained and ((frac is not None and frac != trained["holdout_frac"]) or (langs is not None and sorted(langs) != sorted(trained["holdout_langs"]))):
        print(f"WARNING: --morph-holdout-* differs from the split the checkpoint trained with ({trained}); a mismatch can leak")
    return (0.2 if frac is None else frac), list(langs or []), "flags" if (frac is not None or langs is not None) else "default"
