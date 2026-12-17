"""Rewrite the data paths in fig_*_body.tex from the repo layout to the thesis layout and check the .dat files exist."""

import argparse
import glob
import os
import re

DAT = re.compile(r"\{([^{}]*\.dat)\}")


def retarget(text: str, repo_prefix: str, thesis_prefix: str) -> str:
    return re.sub(r"\{" + re.escape(repo_prefix), "{" + thesis_prefix, text)


def missing(text: str, thesis_prefix: str, root: str) -> list[str]:
    """Referenced .dat paths (thesis layout) with no file under root."""
    out = []
    for path in DAT.findall(text):
        if path.startswith(thesis_prefix) and not os.path.exists(os.path.join(root, path[len(thesis_prefix):])):
            out.append(path)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Rewrite figure data paths to the thesis project layout.")
    p.add_argument("--root", default="output/figures")
    p.add_argument("--prefix", default="figures/", help="Figures folder prefix in the thesis project.")
    args = p.parse_args()
    repo_prefix = args.root.rstrip("/") + "/"
    changed, bad = 0, []
    for path in sorted(glob.glob(os.path.join(args.root, "**", "*.tex"), recursive=True)):
        with open(path, encoding="utf-8") as f:
            old = f.read()
        new = retarget(old, repo_prefix, args.prefix)
        if new != old:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)
            changed += 1
        bad += [(path, m) for m in missing(new, args.prefix, args.root)]
    print(f"rewrote {changed} file(s); {len(bad)} missing .dat reference(s)")
    for path, m in bad[:20]:
        print(f"  {path}: {m}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
