"""Shared checkpoint loading for code outside train.py."""

import torch

from systems.pretraining import model as lm_model
from systems.pretraining import model_configs
from systems.pretraining import train


def load_model_and_config(checkpoint_path: str, device: str = "cpu") -> tuple[lm_model.TransformerLM, train.TrainConfig, dict]:
    """Like load_pretrained_model, but also returns the TrainConfig and the loaded checkpoint dict."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = train.TrainConfig(**ckpt["config"])
    model_cfg = model_configs.get_preset(cfg.model_size)
    model_cfg.max_seq_len = max(model_cfg.max_seq_len, cfg.seq_len)
    model = lm_model.TransformerLM(model_cfg, ckpt["vocab_size"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg, ckpt


def load_pretrained_model(checkpoint_path: str, device: str = "cpu") -> lm_model.TransformerLM:
    """Rebuild a TransformerLM from a train.save_checkpoint file."""
    return load_model_and_config(checkpoint_path, device)[0]
