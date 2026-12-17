"""An exported model reloads with identical outputs."""

import torch

from scripts.release import export_hf
from systems.pretraining import model_configs
from systems.pretraining.oov.model import ByteDecoderConfig, FantaWithByteDecoderModel


OOV_ID, VOCAB, CAP = 260, 262, 8


def _model():
    cfg = model_configs._preset(64, 2, 4, max_seq_len=64)
    bd = ByteDecoderConfig(span_cap=CAP, encoder_dim=32, encoder_layers=1, encoder_heads=2, decoder_dim=48, decoder_layers=2, decoder_heads=4)
    torch.manual_seed(0)
    return FantaWithByteDecoderModel(cfg, VOCAB, OOV_ID, bd).eval()


META = {"vocab_size": VOCAB, "oov_id": OOV_ID, "oov_bytes_cap": CAP}


def test_roundtrip_float32_is_exact(tmp_path):
    model = _model()
    export_hf.export_model(model, META, str(tmp_path), dtype="float32", extra={"source_step": 500})
    loaded, config = export_hf.load_exported(str(tmp_path))
    assert config["source_step"] == 500 and config["oov_bytes_cap"] == CAP and config["format_version"] == export_hf.FORMAT_VERSION
    res = export_hf.compare(model, loaded, VOCAB, OOV_ID, CAP)
    assert res["max_abs_logprob_diff"] == 0.0 and res["top1_agreement"] == 1.0
