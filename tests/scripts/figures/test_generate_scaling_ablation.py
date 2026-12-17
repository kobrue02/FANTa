"""Smoke test of the scaling ablation figures."""

import json

from scripts.figures import generate_scaling_ablation as gsa


def _combined(path, pooled):
    path.write_text(json.dumps({"languages": {"en": {}, "de": {}}, "pooled_bits_per_byte": pooled, "mean_bits_per_byte": pooled + 0.1,
                                "max_over_min": 4.4, "gini": 0.2}))
    return str(path)


def _runs(tmp_path):
    return [f"fanta,1.9e9,{_combined(tmp_path / 'f.json', 1.1)}", f"bpe,2.4e9,{_combined(tmp_path / 'b.json', 1.2)}"]


def test_csv_round_trip_and_render(tmp_path):
    rows = gsa.collect(_runs(tmp_path), {"bpe": 4.0, "fanta": 5.0})
    gsa.write_csv(rows, str(tmp_path / "r.csv"))
    out = tmp_path / "fig"
    written = gsa.render(gsa.read_csv(str(tmp_path / "r.csv")), str(out))
    assert written == ["scaling_ablation_table", "scaling_ablation_tokens", "scaling_ablation_bytes", "scaling_ablation_gap"]
    assert "BPE & 2.40 & 1.2000" in (out / "fig_scaling_ablation_table_body.tex").read_text()
    assert r"\addlegendentry{FANTa}" in (out / "fig_scaling_ablation_bytes_body.tex").read_text()
