"""List which tokenizer or checkpoint produced each result JSON and flag FANTA results that are not from the final config."""

import argparse
import glob
import json
import os

FINAL_VOCAB_SHA = "9ee2d78c45a0a48ff3664586489421ffee0f8da38f8d559f139fe546e624a93e"
FINAL_SEG_SHA = "20869bc70fdfffb43a6ae212cf7d831be159296f1d913957de200a31acee82a3"
FINAL_SEG_NAME = "m5_a0.2_s0"

EXCLUDE = ["aligned_v1", "aligned_v2", "/archive/"]


def provenance_blocks(data: object) -> list[dict]:
    """Return the file's own `_provenance` plus those nested one level down (combined files keep one per model)."""
    out = []
    if isinstance(data, dict):
        if isinstance(data.get("_provenance"), dict):
            out.append(data["_provenance"])
        out += [v["_provenance"] for v in data.values() if isinstance(v, dict) and isinstance(v.get("_provenance"), dict)]
    return out


def classify(path: str, data: dict, prov: dict) -> tuple[str, str]:
    """Return (status, note) with status FINAL, Outdated, OTHER, UNKNOWN or n/a."""
    vocab = prov.get("vocab_json") or {}
    ckpt = prov.get("checkpoint") or {}
    seg = data.get("tokenizer_checkpoint") or ""
    ident = " ".join([os.path.basename(path), ckpt.get("path", ""), seg, vocab.get("path", "")])
    if "bpe" in ident.lower() and not vocab:
        return "n/a", ckpt.get("path", "") or seg
    if vocab.get("sha256"):
        final, note = vocab["sha256"] == FINAL_VOCAB_SHA, f"vocab {vocab['path']} ({vocab['sha256'][:8]})"
    elif ckpt.get("sha256") == FINAL_SEG_SHA:
        final, note = True, ckpt["path"]
    elif "/seg/" in (seg or ckpt.get("path", "")):
        seg = seg or ckpt["path"]
        final, note = FINAL_SEG_NAME in seg, f"tokenizer {seg}"
    elif data.get("system") == "fanta":
        return "UNKNOWN", "fanta result without vocab/tokenizer identity"
    else:
        return "n/a", ckpt.get("path", "")
    if final:
        return "FINAL", note
    by_design = ("m5_a0.2_s1", "mmctx", "nosplit")
    return ("STALE" if "m5_a0.2" in ident and not any(x in ident for x in by_design) else "OTHER"), note


def audit(roots: list[str], exclude: tuple[str, ...] = ()) -> list[dict]:
    rows = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            if any(x in path for x in exclude):
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            for prov in provenance_blocks(data)[:1]:
                status, note = classify(path, data, prov)
                git = prov.get("git") or {}
                rows.append({"file": path, "status": status, "note": note, "created": (prov.get("created_at") or "")[:10],
                             "commit": (git.get("commit") or "")[:8], "dirty": git.get("dirty")})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="List which tokenizer and checkpoint produced each result JSON and flag stale ones.")
    p.add_argument("--roots", nargs="+", default=["output/results", "results"])
    p.add_argument("--only-stale", action="store_true", help="Show only STALE and UNKNOWN rows.")
    args = p.parse_args()
    rows = audit(args.roots, tuple(EXCLUDE))
    counts = {s: sum(r["status"] == s for r in rows) for s in ("FINAL", "STALE", "UNKNOWN", "OTHER", "n/a")}
    order = {"STALE": 0, "UNKNOWN": 1, "OTHER": 2, "FINAL": 3, "n/a": 4}
    for r in sorted(rows, key=lambda r: (order[r["status"]], r["file"])):
        if args.only_stale and r["status"] not in ("STALE", "UNKNOWN"):
            continue
        print(f"{r['status']:8s} {r['created']} {r['commit']:8s} {r['file']}  {r['note']}")
    print(f"\n{len(rows)} files with provenance: {counts}")


if __name__ == "__main__":
    main()
