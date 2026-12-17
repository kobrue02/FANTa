"""Smoke test of the robustness figures and tables."""

import math

import numpy as np

from scripts.figures import generate_robustness_figures as gen
from scripts.robustness import bpb_bootstrap, flores_bits, gap_decomposition


def _windows(rng, n, nats_per_window, nbytes=3000.0):
    return {"nats": nats_per_window * (1 + rng.normal(0, 0.03, n)), "bytes": np.full(n, nbytes)}


def test_robustness_figures_and_tables_render_from_the_analysis_outputs():
    row = lambda g, s, c: {"compression": c, "gini": g, "spread": s, "p95_p5": 1.6}  # noqa: E731
    rows = {"m5_a0.2_s0": row(0.079, 2.6, 6.1), "m5_a0.2_s1": row(0.127, 11.1, 6.3), "m0_a0.2_s2": row(0.09, 3.0, 6.0),
            "m5_a0.2_anchor_only_s0": row(0.2, 8.0, 5.0), "m5_a0.2_anchor_only_s1": row(0.21, 9.0, 5.1)}
    seeds = gen.seeds_table(rows)
    assert "FANTa (final" in seeds and "2.6--11.1" in seeds and "0.103 $\\pm$ 0.034" in seeds
    ref = {"bpe": row(0.241, 11.43, 3.19) | {"p95_p5": 3.07}}
    with_ref = gen.seeds_table(rows, ref)
    assert "BPE & 1 & 3.19 & 0.241 & 11.4 & 3.07" in with_ref
    abl = gen.ablation_table(rows)
    assert "Full objective & 0 & 6.10 & 0.079 & 2.6" in abl and " & 1 & 6.30 & 0.127 & 11.1" in abl
    assert "Anchor term only & 0 & 5.00 & 0.200 & 8.0" in abl and "Gini term only" not in abl

    rng = np.random.default_rng(0)
    langs = [f"l{i}" for i in range(10)]
    fanta = {l: _windows(rng, 30, 1400 + 30 * i) for i, l in enumerate(langs)}
    bpe = {l: _windows(rng, 30, 1200) for l in langs}
    levels = {l: i % 3 for i, l in enumerate(langs)}
    res = bpb_bootstrap.analyze(fanta, bpe, levels=levels, n=100)
    fig = gen.gap_intervals_figure(res)
    assert fig.count("+=") == 10 and "Pooled" in fig and "xtick=\\empty" in fig
    assert "%%" not in fig and "\\%" in fig
    assert "error bars" in gen.gap_by_level_figure(res)
    nb = 1000.0
    f = {l: {"bytes": nb, "bits_per_byte": 1.5, "in_vocab_nats": 0.6 * nb * math.log(2), "oov_decision_nats": 0.1 * nb * math.log(2),
             "oov_byte_nats": 0.8 * nb * math.log(2), "oov_span_bytes": 400.0} for l in langs}
    b = {l: {"bits_per_byte": 1.0} for l in langs}
    rows = gap_decomposition.decompose(f, b)
    dec = {"summary": gap_decomposition.summary(rows, f, levels)}
    body = gen.decomposition_figure(dec)
    assert "ybar stacked" in body and "symbolic x coords={0,1,2}" in body

    rng = np.random.default_rng(1)
    langs = {f"l{i}": 100 + 30 * i for i in range(6)}
    rec = lambda scale: {l: {"group": np.arange(50.0), "nats": base * scale * (1 + rng.normal(0, 0.02, 50)), "bytes": np.full(50, 100.0)} for l, base in langs.items()}  # noqa: E731
    res = flores_bits.analyze(rec(1.3), rec(1.0), n=50)
    table = gen.flores_table(res)
    assert "Gini of bits per sentence" in table and "Languages with a ratio above 1" in table
