"""Smoke test of lm_eval_by_resource_level."""

from scripts.eval import lm_eval_by_resource_level as rl


def test_render_lists_the_family_with_its_chance_level():
    out = rl.render({"fanta": {"sib200_eng_Latn": {"acc,none": 0.9}, "sib200_kan_Knda": {"acc,none": 0.5}}})
    row = next(line for line in out.splitlines() if line.startswith("fanta") and "sib200" in line)
    assert "0.143" in row and "0.400" in row
