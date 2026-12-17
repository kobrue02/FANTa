"""Gate table with every metric per candidate, as Markdown and CSV."""

import csv
import os
from dataclasses import dataclass, field
from typing import Any
from experiments.reports import formatting

GROUPS = ("compression", "fairness", "oov", "morphology", "morphscore", "bpb", "lm_eval", "sib", "compute", "other")
TITLES = {"compression": "compression / fertility", "fairness": "fairness", "oov": "OOV", "morphology": "morphology (training languages)", "morphscore": "MorphScore",
          "bpb": "bits per byte", "lm_eval": "lm-eval", "sib": "SIB-200", "compute": "compute basis", "other": "other"}


def group_of(name: str) -> str:
    """Returns the metric group of a column name."""
    base = name.split(".", 1)[-1]
    if base.startswith("morphscore"):
        return "morphscore"
    if base.startswith("morph"):
        return "morphology"
    if base.startswith(("compression", "heldout_compression", "tokens_per_kb", "fertility", "renyi")):
        return "compression"
    if base.startswith(("gini", "parity")):
        return "fairness"
    if base.startswith("oov"):
        return "oov"
    if base.startswith("bpb"):
        return "bpb"
    if base.startswith("lm_"):
        return "lm_eval"
    if base.startswith(("sib", "n_sib")):
        return "sib"
    if base in ("tokens", "steps", "text_bytes", "tokens_per_byte"):
        return "compute"
    return "other"


def ordered(names: list[str]) -> list[str]:
    """Sorts names by group, stable inside a group."""
    return sorted(dict.fromkeys(names), key=lambda n: GROUPS.index(group_of(n)))


@dataclass
class Row:
    name: str  # candidate or row label
    kind: str  # candidate | reference | comparison | run
    seed: str = "mean"  # "mean" | "std" | seed number
    run: str = ""
    metrics: dict[str, float | None] = field(default_factory=dict)
    suggested: str = "-"  # KEEP | drop | -


@dataclass
class FullPicture:
    gate: str
    columns: list[str]
    mean_rows: list[Row]
    std_rows: list[Row] = field(default_factory=list)
    seed_rows: list[Row] = field(default_factory=list)
    suggestion: str = ""  # e.g. "rule suggests: KEEP a, b"
    notes: list[str] = field(default_factory=list)


def _table(rows: list[Row], cols: list[str], with_suggestion: bool) -> list[str]:
    head = ["candidate", "kind", *(["rule suggests"] if with_suggestion else []), *cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        lines.append("| " + " | ".join([r.name, r.kind, *([r.suggested] if with_suggestion else []), *[formatting.fmt(r.metrics.get(c)) for c in cols]]) + " |")
    return lines


def render(fp: FullPicture) -> str:
    """Renders one Markdown table per metric group, means then standard deviations."""
    out = [f"## {fp.gate}: full picture (seed means; every metric; the rule's choice is only a suggestion)", "", fp.suggestion]
    out += [""] + fp.notes if fp.notes else []
    present = [g for g in GROUPS if any(group_of(c) == g for c in fp.columns)]
    for g in present:
        cols = [c for c in fp.columns if group_of(c) == g]
        out += ["", f"### {TITLES[g]}", ""] + _table(fp.mean_rows, cols, with_suggestion=(g == present[0]))
    if fp.std_rows:
        out += ["", "## seed standard deviation (population std over the seeds of a cell)"]
        for g in present:
            cols = [c for c in fp.columns if group_of(c) == g]
            out += ["", f"### {TITLES[g]} (std)", ""] + _table(fp.std_rows, cols, with_suggestion=False)
    return "\n".join(out) + "\n"


def csv_rows(fp: FullPicture) -> list[list[str]]:
    head = ["gate", "candidate", "kind", "seed", "run", "rule_suggests", *fp.columns]
    rows = [head]
    for r in [*fp.mean_rows, *fp.std_rows, *fp.seed_rows]:
        rows.append([fp.gate, r.name, r.kind, r.seed, r.run, r.suggested, *["" if r.metrics.get(c) is None else repr(r.metrics[c]) for c in fp.columns]])
    return rows


def write(decisions_dir: str, fp: FullPicture) -> tuple[str, str]:
    """Writes <gate>_full.csv and <gate>_full.md and returns both paths."""
    os.makedirs(decisions_dir, exist_ok=True)
    csv_path, md_path = os.path.join(decisions_dir, f"{fp.gate}_full.csv"), os.path.join(decisions_dir, f"{fp.gate}_full.md")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(csv_rows(fp))
    with open(md_path, "w") as f:
        f.write(render(fp))
    return csv_path, md_path
