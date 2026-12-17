"""Smoke test of evaluate_morphology_all."""

import json

from scripts.eval.evaluate_morphology_all import evaluate_cli, main


def _write_fake_result(output_path, result_key, value):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({result_key: value}, f)


def test_main_combines_successful_systems_and_records_failures_under_failed_key(tmp_path, monkeypatch):
    def fake_main(argv):
        name, output_path = argv[0], argv[-1]
        if name == "manta":
            raise ValueError("bad checkpoint")
        _write_fake_result(output_path, name, {"morphology": {"deu_Latn": {"med": 1.0}}})

    monkeypatch.setattr(evaluate_cli, "main", fake_main)

    config_path = tmp_path / "config.yml"
    config_path.write_text(
        f"output_dir: {tmp_path}\n"
        f"combined_output: {tmp_path}/combined.json\n"
        "morphology_gold_dir: data/morphology_gold\n"
        "systems:\n"
        "  - name: bpe\n"
        "    args: [\"--checkpoint\", \"checkpoints/bpe_50k.json\"]\n"
        "  - name: manta\n"
        "    args: [\"--checkpoint\", \"checkpoints/manta_bad.pt\"]\n"
    )

    main(["-c", str(config_path)])

    with open(tmp_path / "combined.json") as f:
        combined = json.load(f)
    assert combined["bpe"] == {"morphology": {"deu_Latn": {"med": 1.0}}}
    assert "manta" not in combined
    assert "bad checkpoint" in combined["_failed"]["manta"]
