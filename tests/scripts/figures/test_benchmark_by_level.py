"""Smoke test of the benchmark-by-level figure."""

import json

from scripts.figures import generate_benchmark_by_level as gen


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"results": {k: {"acc,none": v} for k, v in rows.items()}}, f)


def test_figure_has_two_panels_one_legend_and_a_chance_line(tmp_path):
    for task, prefix in (("sib_in_language", "sib200_"), ("xnli", "xnli_")):
        langs = {"en": 0.4, "de": 0.3, "sw": 0.2, "fr": 0.35} if task == "xnli" else {"ace_Arab": 0.15, "afr_Latn": 0.2, "eng_Latn": 0.25}
        for model, shift in (("bpe", 0.0), ("fanta", 0.01)):
            _write(tmp_path / f"{model}_final_lm_{task}.json", {prefix + k: v + shift for k, v in langs.items()})
    body = gen.figure(str(tmp_path))
    assert body.count(r"\begin{minipage}") == 2 and body.count(r"\addlegendentry") == 2 and body.count("draw[colRef") == 2
    assert "hs bar ours" in body and "hs bar bpe" in body and "%%" not in body
