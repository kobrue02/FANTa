"""Synthetic multilingual byte corpus with tier-dependent profiles for quick tests."""

import random
from typing import Any

LANG_PROFILES: dict[str, dict[str, Any]] = {
    "high_resource": dict(alphabet=list(range(97, 107)), repeat_bias=0.7),
    "mid_resource": dict(alphabet=list(range(97, 123)), repeat_bias=0.4),
    "low_resource_a": dict(
        alphabet=list(range(48, 58)) + list(range(200, 240)), repeat_bias=0.15
    ),
    "low_resource_b": dict(
        alphabet=list(range(1, 40)) + list(range(240, 256)), repeat_bias=0.05
    ),
}


def _gen_sentence(profile: dict[str, Any], min_len: int, max_len: int, rng: random.Random) -> bytes:
    alphabet = profile["alphabet"]
    bias = profile["repeat_bias"]
    length = rng.randint(min_len, max_len)
    common_chunk = [rng.choice(alphabet) for _ in range(3)]
    seq: list[int] = []
    while len(seq) < length:
        if rng.random() < bias:
            seq.extend(common_chunk)
        else:
            seq.append(rng.choice(alphabet))
    return bytes(seq[:length])


def make_synthetic_parallel_groups(
    num_groups: int, langs: list[str] | None = None, min_len: int = 20, max_len: int = 60, seed: int = 0
) -> list[dict[str, bytes]]:
    """Return synthetic parallel groups {lang: byte_seq} shaped like real data."""
    rng = random.Random(seed)
    langs = langs or list(LANG_PROFILES)
    return [
        {
            lang: _gen_sentence(LANG_PROFILES[lang], min_len, max_len, rng)
            for lang in langs
        }
        for _ in range(num_groups)
    ]
