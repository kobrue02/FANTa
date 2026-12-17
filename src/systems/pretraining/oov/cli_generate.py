"""Sample text from a byte-decoder (--oov-bytes-cap) checkpoint."""

import argparse
import json
from typing import Any

import torch

from common.utils import config_file

from systems.pretraining.oov import lm_eval_adapter


def decode_new(adapter: Any, ids: list[int], spans: list[bytes], oov_id: int) -> str:
    """Decode generated ids, taking each OOV id's bytes from the next generated span."""
    pieces, it = [], iter(spans)
    for i in ids:
        pieces.append(next(it) if i == oov_id else adapter.decode([i]))
    return b"".join(pieces).decode("utf-8", errors="replace")


@torch.no_grad()
def generate_text(model: Any, adapter: Any, oov_id: int, cap: int, prompt: str, lang: str | None = None, max_new_tokens: int = 100,
                  temperature: float = 1.0, top_k: int | None = None, device: str = "cpu") -> str:
    """Return only the continuation of a prompt, which starts with eos like a training document."""
    ids, prompt_spans = adapter.encode_batch_with_oov([prompt], [lang])[0]
    ids = [adapter.eos_id] + list(ids)
    if prompt_spans:
        span_bytes, span_lens, oov_idx = lm_eval_adapter.pack_spans(ids, prompt_spans, oov_id, cap)
    else:  # No OOV span in the prompt: start from empty span tensors.
        span_bytes, span_lens = torch.zeros(1, 0, cap, dtype=torch.uint8), torch.zeros(1, 0, dtype=torch.int64)
        oov_idx = torch.full((1, len(ids)), -1, dtype=torch.int64)
    x = torch.tensor([ids], dtype=torch.long)
    out_ids, out_sb, out_sl, _ = model.generate(*(t.to(device) for t in (x, span_bytes, span_lens, oov_idx)),
                                                max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    n_prompt_spans = len(prompt_spans)
    new_spans = [bytes(out_sb[0, r, : int(out_sl[0, r])].tolist()) for r in range(n_prompt_spans, out_sb.size(1))]
    return decode_new(adapter, out_ids[0, len(ids):].tolist(), new_spans, oov_id)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--shard-dir", required=True, help="the --oov-bytes-cap prep the checkpoint trained on")
    p.add_argument("--tokenizer-checkpoint", required=True)
    p.add_argument("--vocab-json", required=True)
    p.add_argument("--system", default="fanta")
    p.add_argument("--prompt", action="append", default=None, help="repeatable; omit for an interactive prompt loop")
    p.add_argument("--lang", default=None, help="language hint for the tokenizer")
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default=None, help="write a JSON file of {prompt, completions}")
    return p


def main(argv: list[str] | None = None) -> None:
    args = config_file.parse_args_with_config(build_arg_parser(), argv)
    lm = lm_eval_adapter.OovThesisLM.from_pretrained(
        args.checkpoint, args.shard_dir, args.tokenizer_checkpoint, args.vocab_json, system=args.system, device=args.device)

    def complete(prompt: str) -> list[str]:
        return [generate_text(lm.model, lm.adapter, lm.oov_id, lm.cap, prompt, args.lang, args.max_new_tokens, args.temperature,
                              args.top_k, args.device) for _ in range(args.num_samples)]

    results = []
    prompts = args.prompt
    while True:
        if prompts is None:
            try:
                prompt = input("prompt> ").strip()
            except EOFError:
                break
            if not prompt or prompt.lower() in ("quit", "exit"):
                break
            batch = [prompt]
        else:
            batch = prompts
        for prompt in batch:
            completions = complete(prompt)
            results.append({"prompt": prompt, "completions": completions})
            for i, text in enumerate(completions):
                print(f"{prompt!r} [{i + 1}/{len(completions)}] -> {text}\n")
        if prompts is not None:
            break
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
