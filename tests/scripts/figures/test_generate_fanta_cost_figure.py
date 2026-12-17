"""Smoke test of the FANTA cost figure."""

from scripts.figures import generate_fanta_cost_figure as mod


LEVELS = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5}


def _model(parity, eng_fertility=1.0):
    return {"token_parity": parity, "fertility": {"eng_Latn": eng_fertility}}


MODELS = {
    "bpe": _model({"a": 3.0, "b": 2.5, "c": 2.0, "d": 1.2, "e": 1.1, "f": 1.0}, eng_fertility=2.0),
    "fanta": _model({"a": 1.0, "b": 1.1, "c": 0.9, "d": 1.0, "e": 1.0, "f": 1.0}, eng_fertility=1.0),
}


def test_figure_is_written_well_formed_with_one_shared_axis(tmp_path):
    from scripts.figures.common import tikz as gtf

    panels = mod.fixed_price_panels(MODELS, ["bpe", "fanta"], 1.0)
    by_panel = gtf.panel_costs_by_level(MODELS, panels, LEVELS, 1_000_000)
    mod.gen_fanta_cost_tex(panels, by_panel, str(tmp_path))
    body = (tmp_path / "fig_fanta_api_cost_body.tex").read_text()
    assert body.count(r"\begin{tikzpicture}") == 2 and body.count("boxplot prepared") == 12
    ymodes = {line for line in body.splitlines() if "ymode=log" in line}
    assert len(ymodes) == 1
