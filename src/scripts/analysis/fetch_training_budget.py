"""Snapshot steps, tokens, wall time and tokenizer identity of the mid-size runs from W&B into a JSON."""

import argparse
import json
import os

ENTITY_PROJECT = "konradbrg-uni/pretraining"
RUNS = {  # label -> W&B run id (aligned_v3.1 is seed 0, aligned_v3.2 is seed 1 of the medium decoders)
    "bpe.decoder.s0": "05d97db0", "m5_a0.2.decoder.s0": "7103b910", "m5_a0.5.decoder.s0": "369d4390",
    "bpe.decoder.s1": "927a63b3", "m5_a0.2.decoder.s1": "f9ad6229", "m5_a0.5.decoder.s1": "30a8023b",
}

OUT = "output/results/exp/aligned_v3/training_budget.json"


def snapshot(run) -> dict:  # type: ignore[no-untyped-def]
    c, s = dict(run.config), dict(run.summary)
    tok = c.get("tokenizer") or {}
    hours = s.get("perf/elapsed_h")
    return {"id": run.id, "name": run.name, "state": run.state, "total_steps": c.get("total_steps"),
            "planned_training_tokens": c.get("planned_training_tokens"), "world_size": c.get("world_size"),
            "elapsed_h": hours, "gpu_h": None if hours is None else hours * c.get("world_size", 1),
            "tokens_per_step": c.get("effective_batch_size", 0) * c.get("seq_len", 0),
            "tokenizer_checkpoint": tok.get("checkpoint"), "vocab_json": tok.get("vocab_json"), "vocab_sha256": tok.get("vocab_sha256"),
            "family": c.get("tokenizer_family")}


def main() -> None:
    p = argparse.ArgumentParser(description="Snapshot training budget and tokenizer identity of the mid-size runs from W&B.")
    p.parse_args()
    import wandb  # imported late so the module loads without wandb

    api = wandb.Api(timeout=60)
    data = {label: snapshot(api.run(f"{ENTITY_PROJECT}/{rid}")) for label, rid in RUNS.items()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    for label, d in data.items():
        print(f"{label:22s} {d['state']:9s} steps {d['total_steps']} tokens {d['planned_training_tokens']} wall {d['elapsed_h']:.2f} h gpu-h {d['gpu_h']:.1f} vocab {str(d['vocab_sha256'])[:8]}")


if __name__ == "__main__":
    main()
