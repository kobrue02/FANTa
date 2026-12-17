"""Builds the job graph of each stage and links dependencies, without writing anything."""

import json
import os
from dataclasses import dataclass, field
from typing import Any

import yaml

from common.data.mix.definition import SOURCE_ORDER
from common.data.spec.schema import spec_from_dict, spec_hash
from experiments.slurm import cmds
from experiments.config import specgen
from experiments.config import wandb_wiring as W
from experiments.slurm.jobs import Job, Wait
from experiments.config.manifest import Manifest, ablations_of, morph_modes_of, morphscore_of, spec_cache_of
from experiments.config.pretrain_config import KINDS
from common.wandb_utils.naming import group_for, describe_factors

STAGES = ("0a_sweep", "G0a_i", "0a_grid", "G0a", "0b", "G0b", "1", "G1", "2")
GATE_STAGES = {"G0a_i": "0a_sweep", "G0a": "0a_grid", "G0b": "0b", "G1": "1"}  # gate -> stage whose results it reads
STAGE_AFTER_GATE = {"0a_grid": "G0a_i", "0b": "G0a", "1": "G0b", "2": "G1", "vs_sweep": "G0b"}  # stage -> gate that must be decided first
PROJECTED_UNTIL = {"0a_grid": "G0a_i", "0b": "G0a", "1": "G0b", "2": "G1", "vs_sweep": "G0b"}  # stage -> gate whose decision its jobs are built from
OPT_IN_STAGES = ("vs_sweep",)  # listed only when their manifest block is enabled
SWEEP_PLACEHOLDER = "{sweep_path}"
SWEEP_ID_PLACEHOLDER = "{sweep_id}"
SENTINEL_TYPES = {"tok_eval", "tok_eval_cpu", "bpb_eval", "lm_eval", "seg_train", "seg_train_long", "bpe_train", "merge"}  # outputs may appear before the job succeeded


def spec_dict_of(path: str) -> dict[str, Any]:
    return specgen.load_yaml(path)


class Layout:
    """Every path of the experiment."""

    def __init__(self, m: Manifest):
        p = m["paths"]
        self.state, self.ckpt, self.vocab, self.results = p["state_root"], p["ckpt_root"], p["vocab_root"], p["results_root"]
        self.data, self.logs, self.cache = p["data_root"], p["logs_root"], p["harvest_cache"]
        self.run_dir = os.path.join(self.state, "run")
        self.vocab_k = int(m["finalists"]["harvest_vocab_size"]) // 1000

    def seg_ckpt(self, run: str) -> str:
        return f"{self.ckpt}/seg/{run}.pt"

    def seg_result(self, run: str) -> str:
        return f"{self.ckpt}/seg/{run}.result.json"

    def bpe_ckpt(self, run: str) -> str:
        return f"{self.ckpt}/seg/{run}.json"

    def tok_eval(self, run: str) -> str:
        return f"{self.results}/tok_eval/{run}.json"

    def postharvest(self, cand: str) -> str:
        return f"{self.results}/postharvest/{cand}.json"

    def final_vocab(self, cand: str) -> str:
        return f"{self.vocab}/final/{cand}_{self.vocab_k}k.json"

    def prep_root(self, t: str) -> str:
        return f"{self.data}/pretrain_data/{t}"

    def shard_dir(self, t: str) -> str:
        return f"{self.prep_root(t)}/final"

    def prep_sh(self, t: str) -> str:
        return f"{self.data}/prep/{t}.sh"

    def heldout_root(self, t: str) -> str:
        return f"{self.data}/heldout/{t}"

    def heldout_dir(self, t: str, source: str) -> str:
        return f"{self.heldout_root(t)}_{source}"

    def model_dir(self, label: str) -> str:
        return f"{self.ckpt}/models/{label}"

    def result(self, kind: str, label: str, suffix: str = "") -> str:
        return f"{self.results}/{kind}/{label}{suffix}.json"


@dataclass
class Ctx:
    m: Manifest
    decisions: dict[str, Any]
    L: Layout
    spec_path: str
    spec_dict: dict[str, Any]
    spec_hash: str
    plan_path: str
    files: dict[str, str] = field(default_factory=dict)  # path -> text, written by runner.materialize
    variant_hashes: dict[str, str] = field(default_factory=dict)  # spec_key -> variant spec hash
    meta_reader: Any = None  # callable(path) -> shards_meta, injected by the runner

    @property
    def sweep_path(self) -> str:
        return self.decisions.get("sweep", {}).get("path") or self.m["sweep"]["sweep_path"] or SWEEP_PLACEHOLDER

    def weights(self) -> dict[str, float] | None:
        if not self.m["segmenter"]["weights_from_sweep"]:
            return None
        return (self.decisions.get("G0a_i") or {}).get("weights")

    def keep(self) -> list[dict[str, Any]]:
        d = self.decisions.get("G0a")
        if d:
            return list(d["keep"])
        return [{"candidate": f"cand{i + 1}", "run": f"cand{i + 1}_s0", "projected": True} for i in range(self.m["gates"]["G0a"]["max_keep"])]

    def confirm(self) -> dict[str, Any]:
        """Returns the stage-2 choices from the G1 decision, else from the manifest."""
        d = self.decisions.get("G1")
        if d:
            return d
        c = self.m["confirm"]
        return {"fanta_rank": c["fanta_rank"], "ablation": dict(c["ablation"])}

    def projects(self) -> dict[str, str]:
        return self.m["wandb"]["projects"]

    def promoted(self) -> list[dict[str, Any]]:
        d = self.decisions.get("G0b")
        if d:
            return list(d["promote"])
        return [{"candidate": f"fanta{i + 1}", "run": f"fanta{i + 1}_s0", "projected": True} for i in range(self.m["gates"]["G0b"]["promote"])]


def make_ctx(m: Manifest, decisions: dict[str, Any] | None = None) -> Ctx:
    L = Layout(m)
    base = spec_dict_of(m["data"]["spec"])
    files: dict[str, str] = {}
    path = m["data"]["spec"]
    plan = m["data"]["plan"]["path"]
    derive = m["data"]["derive"]
    if derive:
        gen = m["data"]["plan"]["generate"]
        plan = f"{L.data}/plan_smoke.json" if gen else plan
        if gen:
            files[plan] = json.dumps(specgen.smoke_plan(gen, list(derive["languages"])), indent=1)
        base = specgen.derive_spec_dict(base, {**derive, "plan_path": plan})
        path = f"{L.run_dir}/specs/{base['name']}.yml"
        files[path] = specgen.header(m, "derived (smoke) data spec") + yaml.safe_dump(base, sort_keys=False)
    h = spec_hash(spec_from_dict(base))
    return Ctx(m, decisions or {}, L, path, base, h, plan, files)


# ---- linking ----


def afterok_safe(m: Manifest, job: Job) -> bool:
    """True for a plain sbatch job that never resubmits itself, so afterok is safe."""
    return job.mode == "sbatch" and not m.resources(job.jtype)["resubmits"]


def add_sentinels(m: Manifest, jobs: list[Job]) -> None:
    """Adds a marker output, touched last, to jobs whose results can appear before they succeed."""
    for j in jobs:
        if j.jtype in SENTINEL_TYPES and not j.wrapper and j.mode != "local":
            marker = f"{m.path_of('state_root')}/run/done/{j.name}.ok"
            j.commands.append(["touch", marker])
            j.outputs.append(marker)


def link(m: Manifest, jobs: list[Job]) -> list[Job]:
    """Turns each job's `after` edges into afterok dependencies or a file wait."""
    add_sentinels(m, jobs)
    by: dict[str, Job] = {}
    for j in jobs:
        files: list[str] = []
        alive: list[str] = list(j.wait.alive_names)
        idle = j.wait.idle_dir
        needs_wait = j.mode in ("waiter_run", "waiter_sbatch")
        for a in j.after:
            d = by[a]
            if d.mode == "local":
                continue
            if afterok_safe(m, d) and not needs_wait:
                j.deps.append((d.name, "afterok"))
            else:
                needs_wait = True
                if not d.outputs:
                    raise ValueError(f"{j.name} must wait for {d.name}, which declares no output files to wait for")
                files += d.outputs
                alive.append(d.slurm_name(m))
                idle = idle or d.idle_dir
        if needs_wait or not j.wait.empty():
            # files replace the earlier afterok edges, a waiter never mixes both
            for dname, _ in j.deps:
                if not by[dname].outputs:
                    raise ValueError(f"{j.name} must wait, but its predecessor {dname} declares no output files to wait for")
                files += by[dname].outputs
                alive.append(by[dname].slurm_name(m))
            j.deps = []
            j.wait = Wait(sorted(set(j.wait.files + files)), j.wait.dirs_json, j.wait.dirs_file, idle, sorted(set(alive)))
            if j.mode == "sbatch":
                j.mode = "waiter_sbatch"
        by[j.name] = j
    return jobs


# ---- stage 0a-i ----


def cache_sentinel(cache_dir: str, h: str) -> str:
    """Returns the DONE marker written when a spec's cache roles are complete."""
    return f"{cache_dir}/{h}/DONE"


FILL_ROLES = "tokenizer_train_anchor,tokenizer_train_text,tuning_dev,tokenizer_eval"
EVAL_CACHE_JTYPES = ("tok_eval", "tok_eval_cpu", "vs_fanta_spans")  # jobs that load the tokenizer_eval parts


def eval_marker(cache_dir: str, h: str) -> str:
    """Returns the marker of a filled eval cache (DONE alone may predate the eval role)."""
    return f"{cache_dir}/{h}/tokenizer_eval.ok"


def with_eval_cache(ctx: Ctx, jobs: list[Job]) -> list[Job]:
    """Makes jobs that load tokenizer_eval parts read the cache and wait for its eval marker."""
    sc = spec_cache_of(ctx.m.raw)
    if sc:
        for j in jobs:
            if j.jtype in EVAL_CACHE_JTYPES:
                j.env = {**j.env, "SPEC_CACHE_DIR": sc["dir"]}
                j.needs_files = [*j.needs_files, eval_marker(sc["dir"], ctx.spec_hash)]
    return jobs


def data_cache_jobs(ctx: Ctx) -> list[Job]:
    """Builds the stage-0a cache-fill jobs for the base and variant specs."""
    sc = spec_cache_of(ctx.m.raw)
    if not sc:
        return []
    d = sc["dir"]
    variants = variant_spec_files(ctx)  # writes the variant specs, which the fill reads
    note = "once-per-spec cache of tokenizer_train_anchor / tokenizer_train_text / tuning_dev / tokenizer_eval (the evals read the eval parts from it); marker files <dir>/<spec hash>/DONE; a re-run is a fast no-op (a timeout is safe to retry)"
    jobs = [Job("0a.data_cache", "0a_sweep", "data_cache", [["mkdir", "-p", d], cmds.fill_spec_cache(ctx.spec_path, d, roles=FILL_ROLES), ["touch", eval_marker(d, ctx.spec_hash)]],
                outputs=[cache_sentinel(d, ctx.spec_hash), eval_marker(d, ctx.spec_hash)],
                meta={"role": "data_cache"}, note=note)]
    extra = {key: (variants[key], ctx.variant_hashes[key]) for key in variants if ctx.variant_hashes[key] != ctx.spec_hash}
    if extra:
        jobs.append(Job("0a.data_cache_variants", "0a_sweep", "data_cache", [["mkdir", "-p", d], *[cmds.fill_spec_cache(p, d) for p, _ in extra.values()]],
                        outputs=[cache_sentinel(d, h) for _, h in extra.values()], meta={"role": "data_cache"}, note=note + "; the 0a_grid segmenter trainings need these marker files"))
    return jobs


def build_sweep(ctx: Ctx) -> list[Job]:
    m, sw = ctx.m, ctx.m["sweep"]
    cache = data_cache_jobs(ctx)
    if not sw["enabled"]:
        return link(m, cache)
    sweep_yml, _ = f"{ctx.L.run_dir}/sweep/sweep.yml", f"{ctx.L.run_dir}/sweep/sweep_base.yml"
    jobs: list[Job] = []
    if not sw["sweep_path"]:
        jobs.append(Job("sweep.register", "0a_sweep", "launcher", [["wandb", "sweep", sweep_yml, "--entity", m["wandb"]["entity"], "--project", ctx.projects()["fanta"]]],
                        mode="local", meta={"role": "sweep_register"}, note="runs on the login node; the driver parses the printed grid search path"))
    for i in range(sw["agents"]):
        jobs.append(Job(f"sweep.agent{i}", "0a_sweep", "sweep_agent", [[cmds.SWEEP_AGENT_WRAPPER, ctx.sweep_path, "--count", str(sw["count_per_agent"])]],
                        wrapper=cmds.SWEEP_AGENT_WRAPPER, meta={"role": "sweep_agent"}, group=group_for(m.id, SWEEP_ID_PLACEHOLDER),
                        env={"SPEC_CACHE_DIR": spec_cache_of(m.raw)["dir"]} if cache else {}, after=[cache[0].name] if cache else [],
                        question="Re-sweep of lambda_fair, lambda_rate and target_rate_anchor at lambda_morph=0 on the aligned spec",
                        note="trials run sequentially inside this job; resubmit this stage's agent to continue past its time limit"))
    return link(m, cache + jobs)


def sweep_inputs(ctx: Ctx) -> dict[str, str]:
    """Returns the sweep YAML and its base config."""
    m = ctx.m
    base = specgen.load_yaml(m["sweep"]["base_config"])
    base.update(m["sweep"]["base_overrides"] or {})
    base.update(data_spec=ctx.spec_path, morphology_gold_dir=m["data"]["morphology_gold_dir"])
    base_path = f"{ctx.L.run_dir}/sweep/sweep_base.yml"
    sweep = specgen.load_yaml(m["sweep"]["template"])
    sweep["command"] = [f"SWEEP_BASE={base_path}" if str(c).startswith("SWEEP_BASE=") else c for c in sweep["command"]]
    sweep["metric"] = {**sweep["metric"], "name": m["sweep"]["objective"]}
    return {base_path: specgen.header(m, "sweep base config (lambda_morph 0)") + yaml.safe_dump(base, sort_keys=False),
            f"{ctx.L.run_dir}/sweep/sweep.yml": specgen.header(m, "W&B sweep definition") + yaml.safe_dump(sweep, sort_keys=False)}


# ---- stage 0a-ii ----


def grid_cells(m: Manifest) -> list[dict[str, Any]]:
    """Returns the candidate cells of the tokenizer grid, curriculum last."""
    g = m["grid"]
    cells = [{"cell": specgen.cell_id(lm, af), "lambda_morph": lm, "anchor_fraction": af, "spec_key": f"a{af:g}"}
             for lm in g["lambda_morph"] for af in g["anchor_fraction"]]
    cur = g["curriculum"]
    if cur["enabled"]:
        cells.append({"cell": specgen.cell_id(cur["lambda_morph"], None), "lambda_morph": cur["lambda_morph"], "anchor_fraction": None, "spec_key": "curr"})
    mm = morph_modes_of(m.raw)
    if mm:  # comparison cells reuse the existing pseudo cell
        base = specgen.cell_id(mm["lambda_morph"], mm["anchor_fraction"])
        for mode, spec in mm["modes"].items():
            cells.append({"cell": specgen.comparison_cell_id(base, spec["short"]), "lambda_morph": mm["lambda_morph"], "anchor_fraction": mm["anchor_fraction"],
                          "spec_key": f"a{mm['anchor_fraction']:g}", "morph_mode": mode, "overrides": {"morph_mode": mode, **spec.get("config", {})}, "comparison_only": True})
    ab = ablations_of(m.raw)
    if ab:  # ablation cells reuse the existing full cell; an arm may set lambda_morph and resource
        for arm in ab["arms"].values():
            lm = arm.get("lambda_morph", ab["lambda_morph"])
            base = specgen.cell_id(lm, ab["anchor_fraction"])
            cells.append({"cell": specgen.ablation_cell_id(base, arm["short"]), "lambda_morph": lm, "anchor_fraction": ab["anchor_fraction"], "spec_key": f"a{ab['anchor_fraction']:g}",
                          "overrides": dict(arm["config"]), "comparison_only": True, "jtype": arm.get("resource", "seg_train")})
    return cells


def cell_seeds(m: Manifest, c: dict[str, Any]) -> list[int]:
    """Returns the grid seeds plus the cell's extra_seeds."""
    return [*m["grid"]["seeds"], *((m["grid"].get("extra_seeds") or {}).get(c["cell"], []))]


def variant_spec_files(ctx: Ctx) -> dict[str, str]:
    """Returns {spec_key: variant spec path} and adds the specs to ctx.files."""
    out: dict[str, str] = {}
    g = ctx.m["grid"]
    for c in grid_cells(ctx.m):
        key = c["spec_key"]
        if key in out:
            continue
        name = f"{ctx.spec_dict['name']}__{key}"
        if c["anchor_fraction"] is None:
            v = specgen.variant_spec_dict(ctx.spec_dict, name, schedule=g["curriculum"]["schedule"], interpolation=g["curriculum"]["interpolation"])
        else:
            v = specgen.variant_spec_dict(ctx.spec_dict, name, anchor_fraction=c["anchor_fraction"])
        if not specgen.differs_only_in_sampling(ctx.spec_dict, v):
            raise ValueError(f"variant spec {name} differs from the base spec outside tokenizer_train_text.sampling")
        path = f"{ctx.L.run_dir}/specs/{name}.yml"
        ctx.files[path] = specgen.header(ctx.m, f"data spec variant {key} (only tokenizer_train_text.sampling differs)") + yaml.safe_dump(v, sort_keys=False)
        ctx.variant_hashes[key] = spec_hash(spec_from_dict(v))
        out[key] = path
    return out


def seg_vocab_size(m: Manifest) -> int:
    cfg = specgen.load_yaml(m["segmenter"]["base_config"])
    cfg.update(m["segmenter"]["overrides"] or {})
    return int(cfg["vocab_size"])


def harvest_fill_job(ctx: Ctx) -> Job:
    """Builds the one cache fill of the vocab_harvest sample, shared by BPE and FANTA."""
    L = ctx.L
    marker = f"{L.data}/harvest/cache_filled_{ctx.spec_hash[:12]}"
    return Job("0a.harvest_cache", "0a_grid", "harvest_cache", [cmds.harvest_cache(ctx.spec_path, L.cache), ["mkdir", "-p", os.path.dirname(marker)], ["touch", marker]],
               outputs=[marker], meta={"role": "harvest_cache"},
               note="fills the per-(spec hash, role, language) sample cache on CPU; the BPE reference (afterok) and every GPU extraction (stage 0b) read it")


def spec_cache_fields(ctx: Ctx, spec_key: str) -> dict[str, Any]:
    """Sets SPEC_CACHE_DIR for a trainer and requires its variant spec's marker."""
    sc = spec_cache_of(ctx.m.raw)
    if not sc:
        return {}
    return {"env": {"SPEC_CACHE_DIR": sc["dir"]}, "needs_files": [cache_sentinel(sc["dir"], ctx.variant_hashes.get(spec_key, ctx.spec_hash))]}


def build_grid(ctx: Ctx) -> list[Job]:
    m, L = ctx.m, ctx.L
    specs = variant_spec_files(ctx)
    jobs: list[Job] = []
    weights = ctx.weights()
    parts = list(m["tokenizer_eval"]["parts"])
    fill = harvest_fill_job(ctx)
    jobs.append(fill)  # runs beside sweep and grid; the BPE reference and stage-0b extraction read this cache
    for c in grid_cells(m):
        for seed in cell_seeds(m, c):
            run = f"{c['cell']}_s{seed}"
            cellf = W.cell_factors(m, c["cell"])
            role, control = W.role_and_control(m, c["cell"])
            tname, ename = f"0a.{run}.train", f"0a.{run}.eval"
            mode = c.get("morph_mode") or ("pseudo" if c["lambda_morph"] else "none")
            cmeta = {"morph_mode": mode, "comparison_only": bool(c.get("comparison_only"))}  # comparison cells are reported, never ranked or kept by G0a
            tspec = W.make_spec(m, tname, "train", "0a_grid", "seg", cellf, seed)
            espec = W.make_spec(m, ename, "eval", "0a_grid", "tokeval", {"tk": "fanta", **cellf}, seed)
            cfg_path = f"{L.run_dir}/configs/seg_{run}.yml"
            paths = {"checkpoint": L.seg_ckpt(run), "vocab_out": f"{L.vocab}/seg/{run}_vocab.json"}
            cfg = specgen.seg_config(m, c["cell"], c["lambda_morph"], seed, specs[c["spec_key"]], paths, weights, c.get("overrides"))
            cfg["wandb_project"] = tspec.project
            cfg["run_name"] = tspec.name
            ctx.files[cfg_path] = specgen.header(m, f"segmenter run {run}") + yaml.safe_dump(cfg, sort_keys=False)
            q = W.question_for(role, cellf, control)
            train = Job(tname, "0a_grid", c.get("jtype", "seg_train"),
                        [W.with_run_id(cmds.seg_train(cfg_path, paths["checkpoint"], paths["vocab_out"], f"{L.vocab}/seg/{run}_vocab_stats.json", tspec.name, tspec.project), tspec)],
                        outputs=[paths["checkpoint"], L.seg_result(run)], meta={"role": "seg_train", "candidate": c["cell"], "run": run, "seed": seed, **cmeta},
                        runs=[tspec], factors=cellf, role=role, control=control, question=q, files=[cfg_path], **spec_cache_fields(ctx, c["spec_key"]))
            ev = Job(ename, "0a_grid", "tok_eval",
                     [W.with_run_id(cmds.tok_eval("fanta", paths["checkpoint"], ctx.spec_path, L.tok_eval(run), run, espec.name, parts, seg_vocab_size(m), "cuda", espec.project,
                                                  m["data"]["morphology_gold_dir"], protocol=m["tokenizer_eval"]["morphology_protocol"],
                                                  morphscore=morphscore_of(m.raw)), espec)],
                     outputs=[L.tok_eval(run)], after=[train.name],
                     meta={"role": "tok_eval", "candidate": c["cell"], "run": run, "seed": seed, "files": {"tok_eval": L.tok_eval(run)}, **cmeta},
                     runs=[espec], factors=cellf, role=role, control=control, question=q)
            jobs += [train, ev]
    ref = m["grid"]["bpe_reference"]
    if ref["enabled"]:
        for seed in ref["seeds"]:
            run = f"bpe_128k_s{seed}"
            bf = W.tokenizer_factors(m, "bpe")
            tname, ename = f"0a.{run}.train", f"0a.{run}.eval"
            tspec = W.make_spec(m, tname, "train", "0a_grid", "bpe", bf, seed)
            espec = W.make_spec(m, ename, "eval", "0a_grid", "tokeval", bf, seed)
            cfg_path = f"{L.run_dir}/configs/ref_{run}.yml"
            ctx.files[cfg_path] = specgen.header(m, f"BPE-128k reference {run}") + yaml.safe_dump({**specgen.bpe_config(m, ctx.spec_path, tspec.name), "wandb_project": tspec.project,
                                                                                                                         "data_role": "vocab_harvest", "data_cache_dir": L.cache}, sort_keys=False)
            ck, vocab = L.bpe_ckpt(run), f"{L.vocab}/seg/{run}_vocab.json"
            bsize = int({**specgen.load_yaml(ref["config"]), **(ref["overrides"] or {})}["vocab_size"])
            q = W.question_for("reference", bf, "")
            train = Job(tname, "0a_grid", "bpe_train", [W.with_run_id(cmds.bpe_train(cfg_path, ck, vocab, f"{L.vocab}/seg/{run}_vocab_stats.json", tspec.name, tspec.project, ctx.spec_path, L.cache), tspec)],
                        outputs=[ck, ck + ".provenance.json"], after=[fill.name], meta={"role": "bpe_train", "candidate": "bpe", "run": run, "seed": seed},
                        runs=[tspec], factors=bf, role="reference", question=q, files=[cfg_path])
            ev = Job(ename, "0a_grid", "tok_eval_cpu",
                     [W.with_run_id(cmds.tok_eval("bpe", ck, ctx.spec_path, L.tok_eval(run), run, espec.name, parts, bsize, "cpu", espec.project, m["data"]["morphology_gold_dir"],
                                                  protocol=m["tokenizer_eval"]["morphology_protocol"], morphscore=morphscore_of(m.raw)), espec)],
                     outputs=[L.tok_eval(run)], after=[train.name],
                     meta={"role": "tok_eval", "candidate": "bpe", "run": run, "seed": seed, "files": {"tok_eval": L.tok_eval(run)}},
                     runs=[espec], factors=bf, role="reference", question=q)
            jobs += [train, ev]
    return link(m, jobs)


# ---- stage 0b ----


def tokenizer_of(ctx: Ctx, cand: str, run: str) -> dict[str, str]:
    """Returns system, checkpoint and vocab json of a tokenizer candidate."""
    L = ctx.L
    if cand == "bpe":
        return {"system": "bpe", "checkpoint": L.bpe_ckpt(run), "vocab_json": ""}
    return {"system": "fanta", "checkpoint": L.seg_ckpt(run), "vocab_json": L.final_vocab(cand)}


def bpe_run(ctx: Ctx) -> str:
    return f"bpe_128k_s{ctx.m['grid']['bpe_reference']['seeds'][0]}"


def build_finalists(ctx: Ctx) -> list[Job]:
    m, L, fin = ctx.m, ctx.L, ctx.m["finalists"]
    cap = int(fin["oov_bytes_cap"])
    jobs: list[Job] = []
    entries = [(k["candidate"], k["run"], True) for k in ctx.keep()]
    if fin["bpe_in_stage"] and m["grid"]["bpe_reference"]["enabled"]:
        entries.append(("bpe", bpe_run(ctx), False))
    for cand, run, is_fanta in entries:
        tok = tokenizer_of(ctx, cand, run)
        tag = f"{m.id}_{cand}"
        sh, ho_sh = L.prep_sh(cand), f"{L.data}/prep/heldout_{cand}.sh"
        vocab = tok["vocab_json"] or None
        prefix = f"0b.{cand}"
        tf = W.tokenizer_factors(m, cand)
        role, control = W.role_and_control(m, cand)
        seed = W.seed_of(run)
        q = W.question_for(role, W.cell_factors(m, cand) or tf, control)
        common = dict(factors=tf, role=role, control=control, question=q)
        if is_fanta:
            hname, oname = f"{prefix}.harvest", f"{prefix}.oov_eval"
            hspec = W.make_spec(m, hname, "harvest", "0b", "harvest", {**tf, "vs": f"{int(fin['harvest_vocab_size']) // 1000}k"}, seed)
            ospec = W.make_spec(m, oname, "oov", "0b", "oovshare", tf, seed)
            jobs.append(Job(hname, "0b", "harvest",
                            [cmds.harvest(ctx.spec_path, tok["checkpoint"], L.cache, int(fin["harvest_vocab_size"]), tok["vocab_json"],
                                          tok["vocab_json"].replace(".json", "_stats.json"), f"{L.data}/harvest/{cand}_token_freq.pkl", hspec.name, hspec.project)],
                            wrapper=cmds.EXTRACT_WRAPPER, outputs=[tok["vocab_json"], tok["vocab_json"] + ".provenance.json"], needs=["0a_grid"],
                            meta={"role": "harvest", "candidate": cand, "run": run}, runs=[hspec], **common,
                            note="reads the cache filled by 0a.harvest_cache (stage 0a, same spec and cache dir); stage 0b starts only when 0a_grid, fill included, is done"))
            jobs.append(Job(oname, "0b", "tok_eval",
                            [W.with_run_id(cmds.tok_eval("fanta", tok["checkpoint"], ctx.spec_path, L.postharvest(cand), cand, ospec.name, ["mix_heldout"],
                                                         seg_vocab_size(m), "cuda", ospec.project, vocab_json=tok["vocab_json"]), ospec)],
                            outputs=[L.postharvest(cand)], after=[hname],
                            meta={"role": "postharvest", "candidate": cand, "run": run, "files": {"postharvest": L.postharvest(cand)}}, runs=[ospec], **common))
        prep_marker, ho_marker = sh + ".submitted_all", ho_sh + ".submitted_all"
        prep_cmds = [cmds.make_jobs_prep(ctx.spec_path, ctx.plan_path, tok["system"], tok["checkpoint"], vocab, cap, L.prep_root(cand), tag, sh),
                     cmds.submit_lines(sh, prep_marker)]
        jobs_json = sh[:-3] + ".jobs.json"
        launch_mode = "waiter_sbatch" if is_fanta else "sbatch"
        after = [f"{prefix}.harvest"] if is_fanta else []
        prep = Job(f"{prefix}.prep_launch", "0b", "launcher", prep_cmds, outputs=[prep_marker], mode=launch_mode, after=after,
                   meta={"role": "prep_launch", "candidate": cand}, **common,
                   note="make_jobs prep --spec writes one sbatch line per (source, language chunk); submit_lines submits them (rerun-safe, stops on the first failure)")
        jobs.append(prep)
        jobs.append(Job(f"{prefix}.merge", "0b", "merge", [cmds.merge(L.prep_root(cand))], outputs=[f"{L.shard_dir(cand)}/shards_meta.json"],
                        mode="waiter_sbatch",
                        wait=Wait(dirs_json=jobs_json, dirs_file="shards_meta.json", idle_dir=f"{L.prep_root(cand)}/parallel", alive_names=[prep.slurm_name(m)]),
                        meta={"role": "merge", "candidate": cand}, **common, note="waits for EVERY prep job's shards_meta.json (prep wrappers resubmit and exit 0 early)"))
        ho_out = [f"{L.heldout_dir(cand, s)}/shards_meta.json" for s in SOURCE_ORDER]
        jobs.append(Job(f"{prefix}.heldout_launch", "0b", "launcher",
                        [cmds.make_jobs_heldout(ctx.spec_path, tok["system"], tok["checkpoint"], vocab, cap, L.heldout_root(cand), ho_sh), cmds.submit_lines(ho_sh, ho_marker)],
                        outputs=[ho_marker, *ho_out], mode=launch_mode, after=after,
                        meta={"role": "heldout_launch", "candidate": cand}, **common, note="outputs = the submit marker + the four held-out shard dirs (done when all four prep jobs finished)"))
    return link(m, jobs)


# ---- stages 1 and 2 ----


def tokenizers_for_pretrain(ctx: Ctx) -> list[dict[str, Any]]:
    """Returns BPE followed by the promoted FANTA candidates in rank order."""
    out = [{"t": "bpe", "run": bpe_run(ctx), **tokenizer_of(ctx, "bpe", bpe_run(ctx))}]
    for p in ctx.promoted():
        out.append({"t": p["candidate"], "run": p["run"], **tokenizer_of(ctx, p["candidate"], p["run"])})
    return out


def read_meta(ctx: Ctx, t: str) -> dict[str, Any]:
    """Returns the merged shards_meta of tokenizer t (synthetic in dry-run)."""
    path = f"{ctx.L.shard_dir(t)}/shards_meta.json"
    if ctx.meta_reader is not None:
        return ctx.meta_reader(path)
    with open(path) as f:
        return json.load(f)


def model_jobs(ctx: Ctx, tok: dict[str, Any], model: str, seed: int, stage: str, overrides: dict[str, Any] | None = None,
               row_suffix: str = "", tag: str = "") -> list[Job]:
    """Builds the train job and chained evals of one (tokenizer, decoder, seed)."""
    from experiments.config import pretrain_config

    m, L, pre = ctx.m, ctx.L, ctx.m["pretrain"]
    t, system = tok["t"], tok["system"]
    label = f"{t}.{model}{('_' + tag) if tag else ''}.s{seed}"
    kind = f"decoder_{system}"
    jtype = "decoder"
    params = dict(pre["decoder"])
    ov = dict(params.pop("config_overrides", {}) or {})
    ov.update((params.pop("system_overrides", {}) or {}).get(system, {}))
    ov.update({"seed": seed, **(overrides or {})})
    out_dir = L.model_dir(label)
    cfg_path = f"{L.run_dir}/configs/pretrain_{label}.yml"
    meta = read_meta(ctx, t)
    # W&B factors: tokenizer, model size, OOV mode, ablation; evals add model tag and variant
    nkind = "oovdec" if system == "fanta" else "dec"
    tf = W.tokenizer_factors(m, t)
    role, control = W.role_and_control(m, t)
    base = {**tf, "sz": params.get("model_size")}
    if system == "fanta":
        base["oov"] = "hybrid"
    if tag:
        base["ab"] = tag.removeprefix("abl_")
    model_tag = "dec"
    q = W.question_for(role, W.cell_factors(m, t) or tf, control)
    tname = f"{stage}.{label}.train"
    tspec = W.make_spec(m, tname, "train", stage, nkind, base, seed)
    cfg, head = pretrain_config.build(kind, meta, name=tspec.name, shard_dir=L.shard_dir(t), output_dir=out_dir, spec_path=ctx.spec_path,
                                      vocab_json=tok["vocab_json"] or None, params=params, overrides=ov, project=tspec.project)
    ctx.files[cfg_path] = specgen.header(m, f"pretraining config {label}") + head + yaml.safe_dump(cfg, sort_keys=False)
    wrapper = KINDS[kind].wrapper
    common = dict(factors=base, role=role, control=control, question=q)
    train = Job(tname, stage, jtype, [cmds.train(wrapper, cfg_path)], wrapper=wrapper, outputs=[f"{out_dir}/final.pt"], idle_dir=out_dir,
                meta={"role": "pretrain", "tokenizer": t, "model": model, "seed": seed, "row": row_suffix, "config": cfg_path,
                      "shards_meta": f"{L.shard_dir(t)}/shards_meta.json", "gpus": m.resources(jtype)["gpus"]}, needs=["0b"], runs=[tspec],
                files=[cfg_path], **common)
    jobs = [train]
    ev = m["evals"]
    row = {"tokenizer": t, "model": model, "seed": seed, "row": row_suffix}
    final = f"{out_dir}/final.pt"
    ef = {**tf, "on": model_tag, **({"ab": base["ab"]} if tag else {})}
    bpb, files, runs = [], {}, []
    ename = f"{stage}.{label}.eval_bpb"
    for s in ev["bpb_sources"]:
        out = L.result("bpb", label, f"_{s}")
        files[f"bpb:{s}"] = out
        sp = W.make_spec(m, ename, f"bpb_{s}", stage, "bpb", {**ef, "ev": s}, seed, len(bpb))
        runs.append(sp)
        bpb.append(W.with_run_id(cmds.bpb_plain(final, L.heldout_dir(t, s), ctx.spec_path, out, sp.name, sp.project), sp))
    jobs.append(Job(ename, stage, "bpb_eval", bpb, outputs=list(files.values()), after=[train.name], meta={"role": "bpb", "files": files, **row}, runs=runs, **common))
    lm, sib = ev["lm_eval"], ev["sib"]
    tasks = list(lm["tasks"]) + (["lambada_multilingual"] if lm["lambada"]["enabled"] else [])
    lmk = "fanta" if system == "fanta" else "bpe"
    kw = dict(shard_dir=L.shard_dir(t), vocab_json=tok["vocab_json"] or None)
    # one job per lm-eval command, so each retries independently
    for tag_, tag_tasks, shots, limit, extra, var in (("tasks", tasks, lm["num_fewshot"], lm["limit"], {}, ""),
                                                      ("sib_zero_shot", list(sib["decoder_tasks"]), sib["decoder_zero_shot_fewshot"], sib["sib_limit"], {"include_path": sib["include_path"]}, "zero_shot"),
                                                      ("sib_in_language", list(sib["decoder_tasks"]), sib["decoder_in_language_fewshot"], sib["sib_limit"], {"include_path": sib["include_path"]}, "inlang")):
        out = L.result("lmeval", label, f"_{tag_}")
        jn = f"{stage}.{label}.eval_lm_{tag_}"
        sp = W.make_spec(m, jn, tag_, stage, "lmeval", {**ef, "ev": tag_}, seed)
        jobs.append(Job(jn, stage, "lm_eval",
                        [W.with_run_id(cmds.lm_eval(lmk, final, tok["checkpoint"], tag_tasks, shots, limit, sp.name, out, sp.project, **kw, **extra), sp)],
                        outputs=[out], after=[train.name], meta={"role": "lm", "files": {f"lm:{tag_}": out}, **row}, runs=[sp], eval_variant=var, **common))
    return jobs


def best_fanta(ctx: Ctx, toks: list[dict[str, Any]], rank: int) -> dict[str, Any]:
    """Returns the FANTA tokenizer with G0b rank `rank` (toks[0] is BPE)."""
    if not 1 <= rank < len(toks):
        raise ValueError(f"fanta rank {rank} is outside 1..{len(toks) - 1} (the G0b promoted FANTA tokenizers)")
    return toks[rank]


def build_stage1(ctx: Ctx) -> list[Job]:
    m = ctx.m
    toks = tokenizers_for_pretrain(ctx)
    jobs: list[Job] = []
    for tok in toks:
        for model in m["pretrain"]["systems"]["bpe" if tok["system"] == "bpe" else "fanta"]:
            jobs += model_jobs(ctx, tok, model, 0, "1")
    return link(m, jobs)


def build_stage2(ctx: Ctx) -> list[Job]:
    m, c = ctx.m, ctx.confirm()
    toks = tokenizers_for_pretrain(ctx)
    best = best_fanta(ctx, toks, c["fanta_rank"])
    extra = [t for t in (best_fanta(ctx, toks, r) for r in m["confirm"].get("extra_fanta_ranks", [])) if t is not best]  # extra FANTAs get the second seed but no ablation
    pair = [toks[0], best, *extra]
    jobs: list[Job] = []
    for seed in m["confirm"]["seeds"]:
        for tok in pair:
            for model in m["confirm"]["models"]:
                jobs += model_jobs(ctx, tok, model, seed, "2")
    ab = c["ablation"]
    if ab["enabled"]:
        jobs += model_jobs(ctx, best, ab["model"], 0, "2", overrides=ab["config_overrides"], row_suffix=f"ablation:{ab['label']}", tag=f"abl_{ab['label']}")
    for xa in m["confirm"].get("extra_ablations", []):  # further one-run ablations on BPE or the best FANTA
        jobs += model_jobs(ctx, toks[0] if xa["tokenizer"] == "bpe" else best, xa["model"], 0, "2", overrides=xa["config_overrides"],
                           row_suffix=f"ablation:{xa['label']}", tag=f"abl_{xa['label']}")
    return link(m, jobs)


BUILDERS ={"0a_sweep": build_sweep, "0a_grid": build_grid, "0b": build_finalists, "1": build_stage1, "2": build_stage2}


def active_stages(m: Manifest) -> tuple[str, ...]:
    """Returns STAGES, plus vs_sweep after G0b when enabled."""
    from experiments.config.vs_manifest import vs_of

    if vs_of(m.raw) is None:
        return STAGES
    i = STAGES.index("G0b") + 1
    return STAGES[:i] + ("vs_sweep",) + STAGES[i:]


def build_stage(ctx: Ctx, stage: str) -> list[Job]:
    """Returns the linked jobs of one stage; generated files accumulate in ctx.files."""
    if stage == "vs_sweep":
        from experiments import vs_sweep

        return with_eval_cache(ctx, vs_sweep.build(ctx))
    if stage not in BUILDERS:
        return []
    if stage == "0a_sweep":
        ctx.files.update(sweep_inputs(ctx))
    return with_eval_cache(ctx, BUILDERS[stage](ctx))
