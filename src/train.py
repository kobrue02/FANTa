"""Single CLI that passes the arguments to the chosen tokenizer's own parser."""

import importlib
import sys
from typing import TextIO

TOKENIZERS = {
    "manta": "systems.tokenization.manta.cli",
    "fanta": "systems.tokenization.fanta.cli",
    "superbpe": "systems.tokenization.superbpe.cli",
    "bpe": "systems.tokenization.bpe.cli",
    "parity_bpe": "systems.tokenization.parity_bpe.cli",
}


def _print_usage(file: TextIO = sys.stdout) -> None:
    names = ", ".join(sorted(TOKENIZERS))
    print(
        f"usage: python train.py {{{'|'.join(sorted(TOKENIZERS))}}} [tokenizer-specific args...]",
        file=file,
    )
    print(f"\navailable tokenizers: {names}", file=file)
    print(
        "see a specific tokenizer's own flags with e.g.:  python train.py fanta --help",
        file=file,
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)

    # Check argv[0] by hand so that plain --help works.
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
    # The return value of main() must not reach sys.exit().
    module.main(argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
