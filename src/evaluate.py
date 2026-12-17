"""Single CLI that evaluates a trained tokenizer checkpoint on held-out data."""

import importlib
import sys
from typing import TextIO

TOKENIZERS = {
    "manta": "systems.tokenization.manta.evaluate",
    "fanta": "systems.tokenization.fanta.evaluate",
    "superbpe": "systems.tokenization.superbpe.evaluate",
    "bpe": "systems.tokenization.bpe.evaluate",
    "parity_bpe": "systems.tokenization.parity_bpe.evaluate",
    "hf_frontier": "systems.tokenization.hf_frontier.evaluate",
    "claude_tokenizer": "systems.tokenization.claude_tokenizer.evaluate",  # token counts only, via the Anthropic API
    "blt": "systems.tokenization.blt.evaluate",
}


def _print_usage(file: TextIO = sys.stdout) -> None:
    names = ", ".join(sorted(TOKENIZERS))
    print(
        f"usage: python evaluate.py {{{'|'.join(sorted(TOKENIZERS))}}} --checkpoint PATH [tokenizer-specific args...]",
        file=file,
    )
    print(f"\navailable tokenizers: {names}", file=file)
    print(
        "see a specific tokenizer's own flags with e.g.:  python evaluate.py fanta --help",
        file=file,
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)

    if not argv:
        _print_usage(sys.stderr)
        return 2
    if argv[0] in ("-h", "--help"):
        _print_usage()
        return 0
    tokenizer = argv[0]
    if tokenizer not in TOKENIZERS:
        _print_usage(sys.stderr)
        print(f"\nerror: unknown tokenizer {tokenizer!r}", file=sys.stderr)
        return 2

    module = importlib.import_module(TOKENIZERS[tokenizer])
    # main() returns a results dict, which must not become the exit status.
    module.main(argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
