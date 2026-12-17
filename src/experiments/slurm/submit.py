"""Submits with sbatch and provides the injectable runners."""

import re
import subprocess
from typing import Protocol


class SubmitError(RuntimeError):
    """sbatch failed or did not print a job id."""


def parse_job_id(out: str) -> str:
    """'12345' or '12345;cluster' -> '12345'."""
    first = out.strip().splitlines()[-1].split(";")[0].strip() if out.strip() else ""
    if not re.fullmatch(r"\d+", first):
        raise SubmitError(f"could not parse a job id from sbatch output {out!r}")
    return first


class Submitter(Protocol):
    def submit(self, argv: list[str]) -> str: ...


class SbatchSubmitter:
    """Runs an sbatch --parsable argv and returns the job id."""

    def submit(self, argv: list[str]) -> str:
        if "--parsable" not in argv:
            raise SubmitError("refusing to submit without --parsable")
        res = subprocess.run(argv, capture_output=True, text=True)
        if res.returncode != 0:
            raise SubmitError(f"{' '.join(argv[:4])}... failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
        return parse_job_id(res.stdout)


class LocalRunner:
    """Runs a login-node command and returns (returncode, output)."""

    def run(self, argv: list[str]) -> tuple[int, str]:
        res = subprocess.run(argv, capture_output=True, text=True)
        return res.returncode, res.stdout + res.stderr


def parse_sweep_path(output: str) -> str:
    """Returns the '<entity>/<project>/<id>' printed by `wandb sweep`."""
    m = re.search(r"wandb agent\s+([\w.-]+/[\w.-]+/[\w.-]+)", output)
    if not m:
        raise SubmitError("could not find 'wandb agent <entity>/<project>/<id>' in the `wandb sweep` output; register it by hand and set sweep.sweep_path")
    return m.group(1)
