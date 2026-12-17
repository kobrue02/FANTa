"""Remove the cluster user name, workspace paths and W&B account from the JSON files of a release folder, in place."""

import argparse
import os
import re

RULES = (
    (re.compile(r"https://wandb\.ai/[^\"\s]+"), "<wandb-url-removed>"),
    (re.compile(r"/pfs/work9/workspace/scratch/tu_zxoqp65-rl-tokenizers"), "$WORK"),
    (re.compile(r"/pfs/data6/home/tu/tu_tu/tu_zxoqp65/work/rl-tokenizers"), "$REPO"),
    (re.compile(r"tu_zxoqp65"), "USER"),
    (re.compile(r"konradbrg-uni"), "WANDB_ENTITY"),
)


def scrub_text(text: str) -> tuple[str, int]:
    total = 0
    for pattern, repl in RULES:
        text, n = pattern.subn(repl, text)
        total += n
    return text, total


def scrub_dir(directory: str, dry_run: bool = False) -> tuple[int, int]:
    files = replacements = 0
    for root, _, names in os.walk(directory):
        for name in names:
            if not name.endswith(".json"):
                continue
            path = os.path.join(root, name)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            new, n = scrub_text(text)
            if n:
                files += 1
                replacements += n
                if not dry_run:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(new)
    return files, replacements


def main() -> None:
    p = argparse.ArgumentParser(description="Remove cluster paths and account names from release JSON files.")
    p.add_argument("directory")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    files, n = scrub_dir(args.directory, args.dry_run)
    print(f"{'would change' if args.dry_run else 'changed'} {files} files, {n} replacements")


if __name__ == "__main__":
    main()
