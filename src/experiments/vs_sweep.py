"""Opt-in, report-only stage `vs_sweep`: FANTA OOV share by vocabulary size and allocation."""

from experiments.slurm import cmds
from experiments.graph import Ctx, Layout, link
from experiments.slurm.jobs import Job
from experiments.config.vs_manifest import vs_of
from systems.tokenization.vocab_alloc.names import cell_stem, size_label

STAGE = "vs_sweep"
ROLES = ("vs_fanta_select", "vs_fanta_spans", "vs_fanta_oov")  # meta roles, kept out of the candidate tables


def fanta_cell_path(L: Layout, v: int, allocation: str) -> str:
    return f"{L.vocab}/vs/{cell_stem('fanta', v, allocation)}.json"


def spans_path(L: Layout) -> str:
    return f"{L.results}/vs/fanta_spans.pkl"


def oov_path(L: Layout, v: int, allocation: str) -> str:
    return f"{L.results}/vs/oov/{cell_stem('fanta', v, allocation)}.json"


def selected_fanta(ctx: Ctx) -> dict[str, str]:
    """Returns candidate, run, checkpoint and token_freq of the tokenizer at G0b rank `fanta_rank`."""
    vs = vs_of(ctx.m.raw)
    promoted = ctx.promoted()
    rank = int(vs["fanta_rank"])  # type: ignore[index]
    if not 1 <= rank <= len(promoted):
        raise ValueError(f"vs_sweep.fanta_rank {rank} is outside 1..{len(promoted)} (the G0b-promoted FANTA tokenizers)")
    p = promoted[rank - 1]
    return {"candidate": p["candidate"], "run": p["run"], "checkpoint": ctx.L.seg_ckpt(p["run"]), "token_freq": f"{ctx.L.data}/harvest/{p['candidate']}_token_freq.pkl"}


def build(ctx: Ctx) -> list[Job]:
    """Returns the linked jobs of the stage, or [] if disabled."""
    m, L = ctx.m, ctx.L
    vs = vs_of(m.raw)
    if vs is None:
        return []
    sizes = list(vs["sizes"])
    parts = list(m["tokenizer_eval"]["parts"])
    jobs: list[Job] = []

    fanta_rules = list(vs["allocations"]["fanta"])
    sel = selected_fanta(ctx)
    fcells = [(v, al, fanta_cell_path(L, v, al)) for al in fanta_rules for v in sizes]
    select = Job("vs.fanta.select", STAGE, "vs_fanta_select",
                 [cmds.vs_fanta_select(sel["token_freq"], sizes, fanta_rules, f"{L.vocab}/vs", str(vs.get("fair_target", "tokens")), ctx.spec_path, sel["checkpoint"], sel["run"])],
                 outputs=[p for _, _, c in fcells for p in (c, c + ".provenance.json")], needs=["0b"],
                 meta={"role": "vs_fanta_select", "segmenter_candidate": sel["candidate"], "segmenter_run": sel["run"], "token_freq": sel["token_freq"]},
                 factors={"tk": "fanta"}, role="treatment", control="allocation=unconstrained",
                 question=f"FANTA lookup vocabularies of {len(sizes)} sizes x {len(fanta_rules)} allocation rules from the token frequencies of segmenter {sel['run']}",
                 note=f"reads the stage-0b harvest pickle of {sel['candidate']} (G0b rank {vs['fanta_rank']}); the tokenizer is NOT retrained per size")
    jobs.append(select)
    spans = spans_path(L)
    spans_job = Job("vs.fanta.spans", STAGE, "vs_fanta_spans", [cmds.vs_fanta_spans(sel["checkpoint"], ctx.spec_path, parts, "cuda", spans)],
                    outputs=[spans, spans + ".provenance.json"], needs=["0a_grid"], meta={"role": "vs_fanta_spans", "segmenter_run": sel["run"]},
                    factors={"tk": "fanta"}, role="treatment", control="allocation=unconstrained",
                    question=f"ONE segmenter pass of {sel['run']} over the tokenizer-eval text, cached as span counts for the per-cell OOV job",
                    note="the tokenizer does not read the vocabulary: its spans are identical for every size and allocation, so one GPU pass serves all cells")
    cell_files = [{"size": v, "allocation": al, "oov": oov_path(L, v, al), "vocab_json": c, "provenance": c + ".provenance.json"} for v, al, c in fcells]
    oov_job = Job("vs.fanta.oov", STAGE, "vs_fanta_oov", [cmds.vs_fanta_oov(spans, f"{L.vocab}/vs", sizes, fanta_rules, f"{L.results}/vs/oov")],
                  outputs=[p for c in cell_files for p in (c["oov"], c["oov"] + ".provenance.json")], after=[select.name, spans_job.name], needs=["0b"],
                  meta={"role": "vs_fanta_oov", "cells": cell_files, "base_eval": L.tok_eval(sel["run"]), "segmenter_run": sel["run"], "spans": spans},
                  factors={"tk": "fanta"}, role="treatment", control="allocation=unconstrained",
                  question="OOV share (macro, worst-15, by script) of every FANTA vocabulary cell from the cached spans",
                  note=f"non-OOV metrics of all FANTA cells come from the existing stage-0a tokenizer eval of {sel['run']} ({L.tok_eval(sel['run'])}): shared across cells by construction")
    jobs += [spans_job, oov_job]
    return link(m, jobs)
