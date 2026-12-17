"""Builds the argv of every job type."""

from typing import Any

PY = "python3"
EXTRACT_WRAPPER = "jobs/prep/extract_fanta_vocab.sh"
SWEEP_AGENT_WRAPPER = "jobs/train_tokenizer/fanta_sweep_agent.sh"


def _tracking(run_name: str, project: str) -> list[str]:
    return ["--run-name", run_name, "--use-wandb", "--wandb-project", project]


def _train(system: str, config: str, ckpt: str, vocab_out: str, stats_out: str, run_name: str, project: str) -> list[str]:
    return [PY, "src/train.py", system, "-c", config, "--output-dir", ckpt, "--vocab-out", vocab_out, "--vocab-stats-out", stats_out,
            *_tracking(run_name, project)]


def _oov(vocab_json: str | None, oov_cap: int) -> list[str]:
    return ["--vocab-json", vocab_json, "--oov-bytes-cap", str(oov_cap)] if vocab_json else []


def seg_train(config: str, ckpt: str, vocab_out: str, stats_out: str, run_name: str, project: str) -> list[str]:
    return _train("fanta", config, ckpt, vocab_out, stats_out, run_name, project)


def bpe_train(config: str, ckpt: str, vocab_out: str, stats_out: str, run_name: str, project: str, spec: str, cache_dir: str) -> list[str]:
    """BPE on the same cached vocab_harvest documents as the FANTA harvest."""
    return [*_train("bpe", config, ckpt, vocab_out, stats_out, run_name, project), "--data-spec", spec, "--data-role", "vocab_harvest", "--data-cache-dir", cache_dir]


def tok_eval(system: str, ckpt: str, spec: str, out: str, key: str, run_name: str, parts: list[str], vocab_size: int, device: str, project: str,
             gold_dir: str | None = None, vocab_json: str | None = None, protocol: str = "heldout", morphscore: dict[str, str] | None = None) -> list[str]:
    argv = [PY, "src/evaluate.py", system, "--checkpoint", ckpt, "--eval-data-source", "spec", "--spec", spec, "--eval-parts", ",".join(parts),
            "--vocab-size", str(vocab_size), "--device", device, "--output", out, "--result-key", key, *_tracking(run_name, project)]
    if gold_dir:
        argv += ["--morphology-gold-dir", gold_dir, "--morphology-protocol", protocol]
    if vocab_json:
        argv += ["--vocab-json", vocab_json]
    if morphscore:  # opt-in MorphScore on the same gold
        argv += ["--morphscore", "--morphscore-gold-dir", morphscore["gold_dir"], "--morphscore-protocol", morphscore["protocol"], "--morphscore-sources", morphscore["sources"]]
    return argv


def fill_spec_cache(spec: str, cache_dir: str, workers: int = 8, roles: str = "") -> list[str]:
    """Fills the spec cache for `roles` (empty means the CLI default); a no-op if already done."""
    return [PY, "-m", "scripts.data_prep.fill_spec_cache", "--spec", spec, "--cache-dir", cache_dir, *(["--roles", roles] if roles else []), "--workers", str(workers)]


def harvest_cache(spec: str, cache_dir: str) -> list[str]:
    return [PY, "-m", "scripts.data_prep.extract_fanta_vocab", "--spec", spec, "--cache-dir", cache_dir, "--cache-only"]


def harvest(spec: str, ckpt: str, cache_dir: str, vocab_size: int, vocab_out: str, stats_out: str, token_freq: str, run_name: str, project: str) -> list[str]:
    return [EXTRACT_WRAPPER, "--spec", spec, "--checkpoint", ckpt, "--cache-dir", cache_dir, "--vocab-size", str(vocab_size), "--vocab-out", vocab_out,
            "--vocab-stats-out", stats_out, "--save-token-freq", token_freq, *_tracking(run_name, project)]


def make_jobs_prep(spec: str, plan: str, system: str, ckpt: str, vocab_json: str | None, oov_cap: int, root: str, tag: str, out_sh: str) -> list[str]:
    return [PY, "-m", "scripts.mix.make_jobs", "prep", "--spec", spec, "--plan", plan, "--system", system, "--checkpoint", ckpt, *_oov(vocab_json, oov_cap),
            "--root", root, "--tag", tag, "--out-sh", out_sh]


def make_jobs_heldout(spec: str, system: str, ckpt: str, vocab_json: str | None, oov_cap: int, out_root: str, out_sh: str) -> list[str]:
    return [PY, "-m", "scripts.mix.make_jobs", "heldout", "--spec", spec, "--system", system, "--checkpoint", ckpt, *_oov(vocab_json, oov_cap),
            "--out-root", out_root, "--out-sh", out_sh]


def submit_lines(script: str, marker: str) -> list[str]:
    """Submits a make_jobs script line by line, then touches the marker."""
    return [PY, "-m", "experiments.slurm.submit_lines", "--script", script, "--marker", marker]


def merge(root: str) -> list[str]:
    return [PY, "-m", "scripts.data_prep.merge_prep_shards", "--parallel-dir", f"{root}/parallel", "--output-dir", f"{root}/final", "--sum-languages"]


def train(wrapper: str, config: str) -> list[str]:
    return [wrapper, "-c", config]


def bpb_plain(ckpt: str, shard_dir: str, spec: str, out: str, run_name: str, project: str) -> list[str]:
    return [PY, "-m", "scripts.analysis.eval_bits_per_byte_by_language", "--checkpoint", ckpt, "--shard-dir", shard_dir, "--spec", spec, "--spec-role", "heldout",
            "--run-name", run_name, "--wandb-project", project, "--json-out", out, "--device", "cuda"]


LM_MODULES = {"bpe": "systems.pretraining.cli_lm_eval", "fanta": "systems.pretraining.oov.cli_lm_eval"}


def lm_eval(kind: str, ckpt: str, tokenizer_ckpt: str, tasks: list[str], fewshot: int, limit: int | None, label: str, out: str, project: str,
            shard_dir: str | None = None, vocab_json: str | None = None, include_path: str | None = None) -> list[str]:
    """lm-eval command; kind is bpe (plain decoder) or fanta (OOV hybrid decoder)."""
    argv = [PY, "-m", LM_MODULES[kind], "--device", "cuda", "--checkpoint", ckpt, "--tokenizer-checkpoint", tokenizer_ckpt, "--tasks", ",".join(tasks),
            "--num-fewshot", str(fewshot), "--label", label, "--output", out, "--use-wandb", "--wandb-project", project, "--run-name", label]
    argv += ["--system", "bpe"] if kind == "bpe" else ["--system", "fanta", "--shard-dir", str(shard_dir)]
    if vocab_json:
        argv += ["--vocab-json", vocab_json]
    if limit:
        argv += ["--limit", str(limit)]
    if include_path:
        argv += ["--include-path", include_path]
    return argv


# ---- vocabulary size x allocation sweep (stage vs_sweep, opt-in) ----


def vs_fanta_select(token_freq: str, sizes: list[int], allocations: list[str], out_dir: str, fair_target: str, spec: str, tokenizer_ckpt: str, tokenizer_run: str) -> list[str]:
    """Selects all FANTA vocabularies from the extraction's token-frequency pickle, without GPU."""
    return [PY, "-m", "systems.tokenization.vocab_alloc.cli", "--load-token-freq", token_freq, "--sizes", ",".join(str(s) for s in sizes),
            "--allocations", ",".join(allocations), "--out-dir", out_dir, "--fair-target", fair_target, "--spec", spec,
            "--segmenter-checkpoint", tokenizer_ckpt, "--segmenter-run", tokenizer_run]


def vs_fanta_spans(checkpoint: str, spec: str, parts: list[str], device: str, out: str) -> list[str]:
    """Tokenizes the eval text once and caches span counts per (part, language)."""
    return [PY, "-m", "systems.tokenization.vocab_alloc.spans", "--checkpoint", checkpoint, "--spec", spec, "--eval-parts", ",".join(parts), "--device", device, "--out", out]


def vs_fanta_oov(spans: str, vocab_dir: str, sizes: list[int], allocations: list[str], out_dir: str) -> list[str]:
    """Computes the OOV share of every vocabulary cell from the cached spans."""
    return [PY, "-m", "systems.tokenization.vocab_alloc.oov", "--spans", spans, "--vocab-dir", vocab_dir, "--sizes", ",".join(str(x) for x in sizes),
            "--allocations", ",".join(allocations), "--out-dir", out_dir]
