"""Consolidate the output directories of parallel prep jobs into one final shard_dir."""

import argparse
import glob
import json
import os
import shutil
import sys
from typing import Any

from common.utils import run_info
from common.data.spec import shards_meta
from common.eval import metrics
from systems.pretraining.oov import side as oov_side


def find_job_dirs(parallel_dir: str) -> list[str]:
    return sorted(
        d for d in glob.glob(os.path.join(parallel_dir, "job_*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "shards_meta.json"))
    )


def _v2_sections(metas: list[dict[str, Any]], job_names: list[str]) -> dict[str, Any]:
    """v2 origin information of the merged corpus: summed counts and ranges, shared identity and one record per job."""
    v2 = shards_meta.merge_shards_meta_v2(metas)
    keys = ("schema_version", "spec", "code", "tokenizer", "processing", "per_language", "per_source")
    out = {k: v2[k] for k in keys if k in v2}
    out["invocation"] = {"argv": list(sys.argv), "args": None, "seed": None, "merged_by": "scripts.data_prep.merge_prep_shards"}
    out["runtime"] = {"merged_at": run_info.utc_now(), "slurm": run_info.slurm_info(), "merge_code": run_info.git_info()}
    out["wandb"] = None
    out["jobs"] = [{"dir": name, "slurm_job_id": ((m.get("runtime") or {}).get("slurm") or {}).get("job_id"),
                    "wandb": m.get("wandb"), "commit": (m.get("code") or {}).get("commit"), "dataset": m.get("dataset"),
                    "num_docs": m.get("num_docs"), "total_tokens": m.get("total_tokens")} for name, m in zip(job_names, metas)]
    return out


def merge(parallel_dir: str, output_dir: str, require_all: bool = True, sum_languages: bool = False) -> dict[str, Any]:
    job_dirs = find_job_dirs(parallel_dir)
    if not job_dirs:
        raise ValueError(f"no completed job (a job_* dir with its own shards_meta.json) found under {parallel_dir}")

    all_attempted = sorted(
        d for d in glob.glob(os.path.join(parallel_dir, "job_*")) if os.path.isdir(d)
    )
    incomplete = [d for d in all_attempted if d not in job_dirs]
    if incomplete:
        msg = f"{len(incomplete)}/{len(all_attempted)} job dir(s) have no shards_meta.json yet (still running/failed): {incomplete}"
        if require_all:
            raise ValueError(msg + "; pass --allow-partial to merge the completed subset anyway")
        print(f"warning: {msg}; merging only the {len(job_dirs)} completed job(s)")

    metas = []
    for d in job_dirs:
        with open(os.path.join(d, "shards_meta.json")) as f:
            metas.append((d, json.load(f)))

    # Every job must agree on these fields.
    # hash_buckets is absent in pre-hash-fallback metas, which means 0.
    for field in ("system", "checkpoint", "vocab_size", "eos_id", "dtype", "hash_buckets", "oov_bytes_cap", "oov_id"):
        values = {meta.get(field, 0) if field in ("hash_buckets", "oov_bytes_cap", "oov_id") else meta[field] for _, meta in metas}
        if len(values) > 1:
            raise ValueError(
                f"jobs disagree on {field!r}: {values}; these are NOT shards from the same "
                "prep batch, refusing to merge (check --parallel-dir points at one system's own "
                "job_* directories, not a mix of bpe and fanta, or different tokenizer checkpoints)"
            )

    os.makedirs(output_dir, exist_ok=True)
    merged_shard_files = []
    shard_idx = 0
    for d, meta in metas:
        for name in meta["shard_files"]:
            src = os.path.join(d, name)
            new_name = f"shard_{shard_idx:05d}.bin"
            shutil.copyfile(src, os.path.join(output_dir, new_name))
            if meta.get("oov_bytes_cap"):
                # OOV side files are shard-local, so a rename is enough.
                for old_side, new_side in zip(oov_side.side_names(name), oov_side.side_names(new_name)):
                    shutil.copyfile(os.path.join(d, old_side), os.path.join(output_dir, new_side))
            merged_shard_files.append(new_name)
            shard_idx += 1

    lang_counts: dict[str, Any] = {}
    dropped_duplicates_by_lang: dict[str, dict[str, int]] = {}
    num_truncated_by_lang: dict[str, int] = {}
    for _, meta in metas:
        for lang, counts in meta["lang_counts"].items():
            if lang in lang_counts and sum_languages:
                # in a mix one language comes from several sources (one job each), so add the counts up
                lang_counts[lang] = {k: lang_counts[lang][k] + v for k, v in counts.items()}
                continue
            if lang in lang_counts:
                raise ValueError(
                    f"language {lang!r} appears in more than one job's lang_counts; "
                    "scripts.mix.make_jobs should never assign one language to "
                    "multiple jobs, so this indicates the --parallel-dir wasn't produced by it"
                )
            lang_counts[lang] = counts
        for lang, c in (meta.get("dropped_duplicates_by_lang") or {}).items():
            dropped_duplicates_by_lang.setdefault(lang, {"docs": 0, "bytes": 0})
            dropped_duplicates_by_lang[lang]["docs"] += c["docs"]
            dropped_duplicates_by_lang[lang]["bytes"] += c["bytes"]
        for lang, n in (meta.get("num_truncated_by_lang") or {}).items():
            num_truncated_by_lang[lang] = num_truncated_by_lang.get(lang, 0) + n

    total_tokens = sum(meta["total_tokens"] for _, meta in metas)
    num_docs = sum(meta["num_docs"] for _, meta in metas)
    lang_token_gini = metrics.gini_coefficient([c["tokens"] for c in lang_counts.values()])

    first_meta = metas[0][1]
    merged = {
        "dataset": "mix" if sum_languages else first_meta["dataset"],
        "langs": sorted(lang_counts),
        "dataset_config": first_meta["dataset_config"],
        "system": first_meta["system"],
        "checkpoint": first_meta["checkpoint"],
        "vocab_size": first_meta["vocab_size"],
        "eos_id": first_meta["eos_id"],
        "dtype": first_meta["dtype"],
        "hash_buckets": first_meta.get("hash_buckets", 0),  # train.py and cli_generate read this for the eval adapter
        "oov_bytes_cap": first_meta.get("oov_bytes_cap", 0),
        "oov_id": first_meta.get("oov_id"),
        "oov_block": first_meta.get("oov_block"),
        "total_tokens": total_tokens,
        "num_docs": num_docs,
        "shard_files": merged_shard_files,
        "lang_counts": lang_counts,
        "lang_token_gini": lang_token_gini,
        "dedup_enabled": first_meta["dedup_enabled"],
        "dropped_duplicate_docs": sum(meta.get("dropped_duplicate_docs", 0) for _, meta in metas),
        "dropped_duplicate_bytes": sum(meta.get("dropped_duplicate_bytes", 0) for _, meta in metas),
        "dropped_duplicates_by_lang": dropped_duplicates_by_lang,
        "tokens_per_language": None,
        "dropped_quota_docs": sum(meta.get("dropped_quota_docs", 0) for _, meta in metas),
        "dropped_quota_by_lang": {},
        "max_doc_bytes": first_meta.get("max_doc_bytes"),
        "num_truncated_docs": sum(meta.get("num_truncated_docs", 0) for _, meta in metas),
        "num_truncated_by_lang": num_truncated_by_lang,
        "merged_from_jobs": [os.path.basename(d) for d, _ in metas],
    }
    if all(meta.get("schema_version") == 2 for _, meta in metas):
        merged.update(_v2_sections([meta for _, meta in metas], [os.path.basename(d) for d, _ in metas]))
    else:
        print("note: not every job wrote shards_meta v2 (re-prep with the current data_prep for full origin information); "
              "the merged meta stays v1")
    with open(os.path.join(output_dir, "shards_meta.json"), "w") as f:
        json.dump(merged, f, indent=2)

    print(
        f"merged {len(metas)} job(s) ({len(lang_counts)} languages) -> {total_tokens:,} tokens, "
        f"{num_docs:,} documents, {len(merged_shard_files)} shards, gini={lang_token_gini:.4f}"
    )
    print(f"wrote {output_dir}/shards_meta.json")
    return merged


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge the outputs of parallel prep jobs into one shard dir.")
    parser.add_argument("--parallel-dir", type=str, required=True,
                         help="Directory containing job_000/, job_001/, ...")
    parser.add_argument("--output-dir", type=str, required=True,
                         help="Merged shard dir.")
    parser.add_argument("--sum-languages", action="store_true",
                         help="Add the counts of languages that appear in several jobs.")
    parser.add_argument("--allow-partial", dest="require_all", action="store_false", default=True,
                         help="Merge the finished jobs even if others are not done.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    merge(args.parallel_dir, args.output_dir, require_all=args.require_all, sum_languages=args.sum_languages)


if __name__ == "__main__":
    main()
