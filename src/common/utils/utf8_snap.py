"""Snap span boundaries inside a UTF-8 character to character boundaries when FANTA_SNAP_TO_CHARS=1."""

import os

SNAP_ENV = "FANTA_SNAP_TO_CHARS"


def enabled() -> bool:
    return os.environ.get(SNAP_ENV) == "1"


def snap_spans(spans: list[bytes]) -> list[bytes]:
    raw = b"".join(spans)
    n = len(raw)
    cuts, pos = [], 0
    for span in spans[:-1]:
        pos += len(span)
        cuts.append(pos)
    snapped = set()
    for c in cuts:
        if c < n and (raw[c] & 0xC0) == 0x80:
            before = c
            while before > 0 and (raw[before] & 0xC0) == 0x80:
                before -= 1
            after = c
            while after < n and (raw[after] & 0xC0) == 0x80:
                after += 1
            c = before if c - before <= after - c else after
        if 0 < c < n:
            snapped.add(c)
    points = [0, *sorted(snapped), n]
    return [raw[a:b] for a, b in zip(points, points[1:])] if n else []
