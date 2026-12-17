"""Span boundaries snap to UTF-8 character boundaries when enabled."""

from common.utils import bytes_utils, utf8_snap


def test_hook_in_spans_from_boundaries(monkeypatch):
    raw = "今日".encode()
    actions = [0] * len(raw)
    actions[0] = 1
    monkeypatch.setenv(utf8_snap.SNAP_ENV, "1")
    spans = bytes_utils.spans_from_boundaries(raw, actions)
    assert b"".join(spans) == raw and all((s[0] & 0xC0) != 0x80 for s in spans)
    monkeypatch.delenv(utf8_snap.SNAP_ENV)
    assert bytes_utils.spans_from_boundaries(raw, actions)[0] == raw[:1]
