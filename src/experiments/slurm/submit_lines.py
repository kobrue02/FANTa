"""Submits the sbatch lines of a make_jobs script one by one, safely rerunnable."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from typing import Callable

from common.utils import atomic_io
from experiments.slurm.submit import parse_job_id


def sbatch_lines(script: str) -> list[str]:
    with open(script) as f:
        return [ln.strip() for ln in f if ln.strip().startswith("sbatch ")]


def output_dir_of(argv: list[str]) -> str | None:
    return argv[argv.index("--output-dir") + 1] if "--output-dir" in argv else None


def active_ids(run: Callable[[list[str]], str] | None = None) -> set[str] | None:
    """Returns the ids of this user's queued or running jobs, or None without squeue."""
    if run is None:
        if not shutil.which("squeue"):
            return None
        def run(argv: list[str]) -> str:
            return subprocess.run(argv, capture_output=True, text=True).stdout
    return {x.strip() for x in run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"]).split()}


def submit_all(script: str, marker: str, submit: Callable[[list[str]], str], active: set[str] | None, exists: Callable[[str], bool] = os.path.exists) -> dict[str, int]:
    """Returns submitted, finished and queued counts; raises on the first sbatch failure."""
    rec_path = script + ".submitted.json"
    record: dict[str, str] = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
    counts = {"submitted": 0, "finished": 0, "queued": 0}
    for line in sbatch_lines(script):
        argv = shlex.split(line)
        out = output_dir_of(argv)
        if out and exists(os.path.join(out, "shards_meta.json")):
            counts["finished"] += 1
            continue
        if line in record and active is not None and record[line] in active:
            counts["queued"] += 1
            continue
        if "--parsable" not in argv:
            argv.insert(1, "--parsable")
        record[line] = submit(argv)
        counts["submitted"] += 1
        atomic_io.write_json(rec_path, record, tmp_suffix=".tmp", indent=1)
    os.makedirs(os.path.dirname(os.path.abspath(marker)), exist_ok=True)
    with open(marker, "w") as f:
        f.write(json.dumps(counts))
    return counts


def real_submit(argv: list[str]) -> str:
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"sbatch failed ({res.returncode}) for {' '.join(argv[:6])}...: {res.stderr.strip() or res.stdout.strip()}")
    return parse_job_id(res.stdout)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Submit the sbatch lines of a make_jobs script one by one, safe to rerun.")
    p.add_argument("--script", required=True, help="sbatch lines written by make_jobs")
    p.add_argument("--marker", required=True, help="written when every line is submitted or finished")
    args = p.parse_args(argv)
    try:
        counts = submit_all(args.script, args.marker, real_submit, active_ids())
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"submit_lines {args.script}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
