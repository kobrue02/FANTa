"""Smoke test of the resource-level TikZ figure."""

import os

from scripts.figures import generate_tikz_figures as tikz


def _row(name, family, spread, avg_compression, idx):
    return {
        "name": name,
        "short": tikz.short_name(name),
        "family": family,
        "avg_compression": avg_compression,
        "gini": 0.5,
        "spread": spread,
        "idx": idx,
    }


def test_resource_level_aggregates_baselines_keeps_fanta_individual(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tikz.lang2tax, "load_resource_levels",
        lambda codes: ({"en": 5, "lang_a": 1, "lang_b": 1}, []),
    )
    rows = [
        _row("fanta", "This work", spread=2.5, avg_compression=3.2, idx=0),
        _row("bpe", "Reproduced baselines", spread=2.0, avg_compression=3.0, idx=1),
        _row("modelA", "Chinese labs", spread=10.0, avg_compression=4.0, idx=2),
        _row("modelB", "Chinese labs", spread=12.0, avg_compression=4.5, idx=3),
    ]
    models = {
        "fanta": {"token_parity": {"en": 1.0, "lang_a": 1.3, "lang_b": 1.1}},
        "bpe": {"token_parity": {"en": 1.0, "lang_a": 1.1, "lang_b": 1.2}},
        "modelA": {"token_parity": {"en": 1.0, "lang_a": 2.0, "lang_b": 4.0}},
        "modelB": {"token_parity": {"en": 1.0, "lang_a": 3.0, "lang_b": 5.0}},
    }
    families = tikz.compute_families(rows)
    out_dir = str(tmp_path)
    tex, counts, unresolved = tikz.gen_resource_level_tex(rows, models, families, out_dir)

    assert os.path.exists(os.path.join(out_dir, "resourcelevel_0.dat"))
    assert os.path.exists(os.path.join(out_dir, "resourcelevel_1.dat"))
    assert not os.path.exists(os.path.join(out_dir, "resourcelevel_2.dat"))
    assert not os.path.exists(os.path.join(out_dir, "resourcelevel_3.dat"))
    repro_path = os.path.join(out_dir, f"resourcelevel_family_{tikz.fam_key('Reproduced baselines')}.dat")
    assert not os.path.exists(repro_path)
    china_path = os.path.join(out_dir, f"resourcelevel_family_{tikz.fam_key('Chinese labs')}.dat")
    assert os.path.exists(china_path)

    with open(china_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert "1 3.5000 3.0000 4.0000" in lines

    assert "fill between" not in tex
    assert tex.count(r"\addlegendentry{FANTa}") == 1
    assert tex.count(r"\addlegendentry{BPE}") == 1
    assert tex.count(r"\addlegendentry{Reproduced baselines}") == 0
    assert tex.count(r"\addlegendentry{Chinese labs}") == 1
    assert "hs ours" in tex
