"""Smoke test of combine_decoder_results."""

import json

from scripts.eval.combine_decoder_results import main


def _write(tmp_path, name, record):
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f)
    return str(path)


def test_main_writes_the_combined_json_to_output(tmp_path):
    all_bpe = _write(tmp_path, "all_bpe.json", {
        "label": "bpe", "benchmark": ["xnli"], "results": {"xnli": {"accuracy": 0.42, "n": 100}},
    })
    output_path = tmp_path / "combined.json"

    main(["--input", all_bpe, "--output", str(output_path)])

    with open(output_path) as f:
        combined = json.load(f)
    assert combined["bpe"]["xnli"]["accuracy"] == 0.42
