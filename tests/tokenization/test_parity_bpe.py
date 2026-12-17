"""A parity BPE checkpoint reloads identically."""

from systems.tokenization.parity_bpe.train import ParityBPEConfig, ParityBPETrainer


def test_trainer_saves_and_reloads_via_tokenizer_json(tmp_path):
    from systems.tokenization.parity_bpe.inference import load_checkpoint

    out_path = str(tmp_path / "model.json")
    cfg = ParityBPEConfig(vocab_size=280, output_dir=out_path)
    groups = [{"eng": "hello world", "deu": "hallo welt"}] * 20
    trainer = ParityBPETrainer(cfg, groups, eval_groups=groups)
    model, _, _ = trainer.train()

    reloaded = load_checkpoint(out_path)
    assert reloaded.num_parameters() == model.num_parameters()
    assert reloaded.encode_spans("hello world") == model.encode_spans("hello world")
