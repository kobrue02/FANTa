"""Standalone text generation from a train checkpoint, interactive or scripted via --prompt."""

import argparse
import glob
import json
import os
from typing import Any

from common.utils import config_file

from systems.pretraining import checkpoint_io
from systems.pretraining import model as lm_model
from systems.pretraining import tokenizer_adapter


def generate_text(
    model: lm_model.TransformerLM,
    adapter: tokenizer_adapter.TokenizerAdapter,
    prompt: str,
    lang: str | None = None,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int | None = None,
    device: str = "cpu",
) -> str:
    """Return only the decoded continuation, without the prompt."""
    import torch

    ids = adapter.encode(prompt, lang=lang)
    ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    generated = model.generate(ids_tensor, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    new_ids = generated[0, len(ids):].tolist()
    return adapter.decode(new_ids).decode("utf-8", errors="replace")


def discover_checkpoints(root: str = "checkpoints") -> list[str]:
    """List every step_*.pt and final.pt under root, newest first, without loading any of them."""
    paths = glob.glob(os.path.join(root, "**", "*.pt"), recursive=True)
    return sorted(paths, key=os.path.getmtime, reverse=True)


def load_checkpoint_and_resolve_tokenizer(
    checkpoint_path: str, device: str = "cpu"
) -> tuple[lm_model.TransformerLM, str, str, int, int]:
    """Load a checkpoint once, with the tokenizer matching the shard_dir it stores."""
    from systems.pretraining import shard_dataset

    model, cfg, ckpt = checkpoint_io.load_model_and_config(checkpoint_path, device)

    meta = shard_dataset.load_shard_meta(cfg.shard_dir)
    return model, meta["system"], meta["checkpoint"], ckpt["step"], meta.get("hash_buckets", 0)


def _prompt_for_checkpoint(checkpoints_dir: str) -> str:
    paths = discover_checkpoints(checkpoints_dir)
    if not paths:
        raise SystemExit(
            f"no .pt checkpoints found under {checkpoints_dir!r}; pass --checkpoint "
            "directly, or --checkpoints-dir if your checkpoints live somewhere else"
        )
    print(f"Found {len(paths)} checkpoint(s) under {checkpoints_dir!r} (newest first):\n")
    for i, path in enumerate(paths):
        import datetime

        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")
        size_gb = os.path.getsize(path) / 1e9
        print(f"  [{i}] {path}  ({mtime}, {size_gb:.1f}GB)")
    while True:
        choice = input(f"\nSelect a checkpoint [0-{len(paths) - 1}]: ").strip()
        try:
            return paths[int(choice)]
        except (ValueError, IndexError):
            print(f"enter a number between 0 and {len(paths) - 1}")


def interactive_main(args: argparse.Namespace) -> None:
    checkpoint_path = args.checkpoint or _prompt_for_checkpoint(args.checkpoints_dir)

    print(f"\nLoading {checkpoint_path} ...")
    try:
        model, system, tokenizer_checkpoint, step, hash_buckets = load_checkpoint_and_resolve_tokenizer(
            checkpoint_path, device=args.device
        )
        print(f"loaded: system={system!r}, trained to step {step:,}")
    except FileNotFoundError as e:
        print(
            f"couldn't auto-resolve the tokenizer this checkpoint was trained with ({e}) "
            "; falling back to manual entry."
        )
        model = checkpoint_io.load_pretrained_model(checkpoint_path, device=args.device)
        system = input(f"system ({', '.join(tokenizer_adapter.ALL_SYSTEMS)}): ").strip()
        tokenizer_checkpoint = input("tokenizer checkpoint path: ").strip()
        # The manual-entry path has no shard_dir to read this from.
        hash_buckets = args.hash_buckets

    vocab_json = args.vocab_json
    if system in tokenizer_adapter._SPAN_SYSTEMS and not vocab_json:
        vocab_json = input(f"{system!r} needs its vocab.json path (--vocab-out at training time): ").strip()
    adapter = tokenizer_adapter.TokenizerAdapter.load(
        system, tokenizer_checkpoint, vocab_json_path=vocab_json or None, device=args.device,
        num_hash_buckets=hash_buckets,
    )

    print(
        f"\nReady: generating up to {args.max_new_tokens} tokens per prompt "
        f"(temperature={args.temperature}, num_samples={args.num_samples}).\n"
        "Type a prompt and press enter (empty line or 'quit' to exit).\n"
    )
    while True:
        try:
            prompt = input("prompt> ").strip()
        except EOFError:
            break
        if not prompt or prompt.lower() in ("quit", "exit"):
            break
        for i in range(args.num_samples):
            continuation = generate_text(
                model, adapter, prompt, lang=args.lang, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=args.top_k, device=args.device,
            )
            prefix = f"[{i + 1}/{args.num_samples}] " if args.num_samples > 1 else ""
            print(f"{prefix}{continuation}\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text from a systems.pretraining.train checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None, help="omit to select one interactively")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints", help="where interactive mode searches for checkpoints")
    parser.add_argument("--system", choices=tokenizer_adapter.ALL_SYSTEMS, default=None, help="auto-resolved in interactive mode")
    parser.add_argument("--tokenizer-checkpoint", type=str, default=None, help="auto-resolved in interactive mode")
    parser.add_argument("--vocab-json", type=str, default=None, help="required for the span-family systems (manta/fanta)")
    parser.add_argument("--hash-buckets", type=int, default=0, help="must match the data_prep.py run of the training shards")
    parser.add_argument("--prompt", action="append", default=None, help="repeatable; omit for interactive mode")
    parser.add_argument("--lang", type=str, default=None, help="language hint for the tokenizer")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=1, help="completions per prompt")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default=None, help="write a JSON file of {prompt, completions}")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="pretraining")
    parser.add_argument("--run-name", type=str, default="")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)

    if not args.prompt:
        interactive_main(args)
        return

    missing = [
        flag for flag, val in [
            ("--checkpoint", args.checkpoint), ("--system", args.system),
            ("--tokenizer-checkpoint", args.tokenizer_checkpoint),
        ] if not val
    ]
    if missing:
        raise SystemExit(f"--prompt was given (batch mode) but {', '.join(missing)} is also required")

    model = checkpoint_io.load_pretrained_model(args.checkpoint, device=args.device)
    adapter = tokenizer_adapter.TokenizerAdapter.load(
        args.system, args.tokenizer_checkpoint, vocab_json_path=args.vocab_json, device=args.device,
        num_hash_buckets=args.hash_buckets,
    )

    results: list[dict[str, Any]] = []
    table_rows: list[list[Any]] = []
    for prompt in args.prompt:
        print(f"prompt: {prompt!r}\n")
        completions = []
        for i in range(args.num_samples):
            continuation = generate_text(
                model,
                adapter,
                prompt,
                lang=args.lang,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                device=args.device,
            )
            completions.append(continuation)
            table_rows.append([prompt, i, continuation])
            print(f"--- sample {i + 1}/{args.num_samples} ---")
            print(continuation)
            print()
        results.append({"prompt": prompt, "completions": completions})

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote {len(results)} prompt(s) x {args.num_samples} sample(s) to {args.output}")

    if args.use_wandb:
        import wandb

        run = wandb.init(  # type: ignore[attr-defined]
            project=args.wandb_project,
            name=args.run_name or None,
            job_type="generate",
            config={
                "checkpoint": args.checkpoint,
                "system": args.system,
                "tokenizer_checkpoint": args.tokenizer_checkpoint,
                "prompts": args.prompt,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "num_samples": args.num_samples,
            },
        )
        run.log({"generations": wandb.Table(columns=["prompt", "sample_index", "completion"], data=table_rows)})  # type: ignore[attr-defined]
        run.finish()
        print(f"logged {len(table_rows)} generated sample(s) to wandb project={args.wandb_project!r}")


def run_quick_test() -> None:
    """Run generate_text end to end with a tiny untrained model and a real bpe tokenizer."""
    from systems.tokenization.bpe import model as bpe_model_module
    from systems.tokenization.bpe import train as bpe_train

    from systems.pretraining import model as lm_model
    from systems.pretraining import model_configs

    sentences = [text for group in bpe_train._QUICK_TEST_GROUPS for text in group.values()]
    bpe_model = bpe_model_module.fit_bpe(sentences, vocab_size=384)
    id_to_bytes = tokenizer_adapter.TokenizerAdapter._native_id_to_bytes("bpe", bpe_model)
    adapter = tokenizer_adapter.TokenizerAdapter("bpe", bpe_model, id_to_bytes, span_to_id=None, device="cpu")

    model_cfg = model_configs.get_preset("tiny")
    model_cfg.max_seq_len = 64
    model = lm_model.TransformerLM(model_cfg, adapter.vocab_size)
    model.eval()

    continuation = generate_text(model, adapter, "The quick brown fox", max_new_tokens=16, device="cpu")
    assert isinstance(continuation, str)
    assert len(continuation) > 0

    # Build the table main() logs, without wandb.init or network access.
    import wandb

    table = wandb.Table(columns=["prompt", "sample_index", "completion"], data=[["The quick brown fox", 0, continuation]])  # type: ignore[attr-defined]
    assert table is not None

    print("systems.pretraining.cli_generate quick test passed:")
    print(f"  continuation: {continuation!r}")


if __name__ == "__main__":
    main()
