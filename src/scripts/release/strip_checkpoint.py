"""Strip a pretraining checkpoint to what is needed to load and evaluate the model (drops the optimizer state)."""

import argparse
import os

import torch

DROP = ("optim", "sched", "scaler")


def strip(checkpoint: str, out: str, dtype: str | None) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    kept = {k: v for k, v in ckpt.items() if not any(d in k for d in DROP)}
    dropped = sorted(set(ckpt) - set(kept))
    if "model_state_dict" not in kept:
        raise KeyError(f"{checkpoint} has no model_state_dict; keys: {sorted(ckpt)}")
    if dtype:
        target = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        kept["model_state_dict"] = {k: v.to(target) if v.is_floating_point() else v for k, v in kept["model_state_dict"].items()}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save(kept, out)
    n_params = sum(v.numel() for v in kept["model_state_dict"].values())
    return {"kept": sorted(kept), "dropped": dropped, "tensors": len(kept["model_state_dict"]), "parameters": n_params,
            "in_gb": os.path.getsize(checkpoint) / 1e9, "out_gb": os.path.getsize(out) / 1e9}


def main() -> None:
    p = argparse.ArgumentParser(description="Strip a pretraining checkpoint for release.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default=None, help="Cast float weights (default: unchanged).")
    args = p.parse_args()
    info = strip(args.checkpoint, args.out, args.dtype)
    print(f"kept {info['kept']}, dropped {info['dropped']}; {info['tensors']} tensors, {info['parameters'] / 1e9:.3f}B parameters; "
          f"{info['in_gb']:.1f} GB -> {info['out_gb']:.1f} GB ({args.out})")


if __name__ == "__main__":
    main()
