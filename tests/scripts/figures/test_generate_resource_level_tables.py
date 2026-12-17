"""Smoke test of the resource-level tables."""

from scripts.figures import generate_resource_level_tables as g


def test_nosplit_body_deltas_and_balance(monkeypatch):
    monkeypatch.setattr(g, "level_of", lambda k: 5 if k in ("zh", "wuu", "ja", "ko") else 1)
    langs = ["zh", "wuu", "ja", "ko", "th", "km", "de"]
    old = {l: 2.0 for l in langs}
    new = {l: 1.9 for l in langs}
    bpe = {l: 1.5 for l in langs}
    tex, stats = g.nosplit_body({"fineweb2": (new, old, bpe), "wikipedia": (new, old, bpe)})
    assert tex.count("\\begin{tabular}") == tex.count("\\end{tabular}") == 1
    assert tex.count("{") == tex.count("}")
    assert "$-$0.100" in tex
    assert stats["Level 5 mean"]["n"] == (4, 4) and stats["All languages"]["n"] == (7, 7)
