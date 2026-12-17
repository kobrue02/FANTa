"""W&B logging helpers shared by the training and eval loops, all no-ops when W&B is off."""

import math
import os
import re
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from common.wandb_utils import naming

ALERT_ENV = "WANDB_ALERTS"
NAME_FACTOR_KEYS = ("lambda_morph", "lambda_fair", "lambda_rate", "anchor_fraction", "curriculum", "vocab_size", "hash_buckets", "oov_mode",
                    "ablation", "model_size", "tokenizer_family", "fair_vocab")
PROBE_SENTENCES = [  # The same probe sentences at every eval make tokenization drift visible.
    ("en", "The quick brown fox jumps over the lazy dog."), ("de", "Donaudampfschifffahrtsgesellschaft ist ein langes Wort."),
    ("fr", "Les enfants jouaient tranquillement dans le jardin."), ("es", "Ella no quiere comprar esos libros caros."),
    ("tr", "Evlerimizdekilerle konusabileceklerini sanmiyorum."), ("fi", "Talossammekin on kolme huonetta."),
    ("hu", "A haziasszonyoknak nagyon tetszettek a viragok."), ("ru", "Он не хотел идти домой после работы."),
    ("ar", "ذهب الطلاب إلى المدرسة في الصباح الباكر."), ("hi", "बच्चे बगीचे में खेल रहे थे।"),
    ("zh", "我们明天早上去图书馆看书。"), ("ja", "彼女は毎朝公園を散歩します。"), ("ko", "저는 어제 친구와 영화를 봤어요."),
    ("sw", "Watoto walikuwa wakicheza bustanini jana."), ("yo", "Àwọn ọmọ ń ṣeré ní ọgbà."), ("am", "ልጆቹ በአትክልት ቦታ ውስጥ ይጫወቱ ነበር።"),
    ("ta", "குழந்தைகள் தோட்டத்தில் விளையாடிக் கொண்டிருந்தார்கள்."), ("vi", "Những đứa trẻ đang chơi trong vườn."),
    ("pl", "Dzieci bawily sie spokojnie w ogrodzie."), ("fa", "بچه‌ها در باغ بازی می‌کردند."),
]


def raw_run(run: Any) -> Any:
    """Return the underlying wandb run, or None when disabled."""
    return getattr(run, "wandb_run", run) if run is not None else None


def enabled(run: Any) -> bool:
    return run is not None and getattr(run, "enabled", True) and raw_run(run) is not None


def _env_pairs(name: str) -> dict[str, str]:
    """Parse a `k=v;k=v` env value (`sbatch --export` cannot carry commas)."""
    return dict(p.split("=", 1) for p in os.environ.get(name, "").split(";") if "=" in p)


def env_factors() -> dict[str, Any]:
    """Return EXPERIMENT_FACTORS as typed factors."""
    return {k: naming._parse_value(v) for k, v in _env_pairs("EXPERIMENT_FACTORS").items()}


def factors_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the registered naming factors present in a flat run config."""
    out = {}
    for k in NAME_FACTOR_KEYS:
        v = config.get(k)
        if isinstance(v, (int, float, str)) and not isinstance(v, bool) and v != "":
            out[k] = v
    return out


def derive_name(kind: str, key: str, config: Mapping[str, Any], spec_name: str | None = None, job_id: str | None = None) -> str | None:
    """Derive a standalone run name, or None when the config carries no registered factor."""
    nkind = naming.TRACKING_KIND.get(kind) or (kind if kind in naming.KINDS else None)
    factors = {**factors_from_config(config), **env_factors()}
    if nkind is None or not factors:
        return None
    if spec_name and "sp" not in factors:
        factors["sp"] = spec_name
    seed = config.get("seed")
    try:
        return naming.make_run_name(os.environ.get("EXPERIMENT_ID") or "adhoc", os.environ.get("EXPERIMENT_STAGE") or "x", nkind, factors,
                                    seed if isinstance(seed, int) and not isinstance(seed, bool) else None, job_id)
    except (KeyError, ValueError):
        return None


def experiment_block(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the `experiment` config block from EXPERIMENT_* env overlaid with explicit values."""
    env = os.environ
    block: dict[str, Any] = {
        "id": env.get("EXPERIMENT_ID"), "stage": env.get("EXPERIMENT_STAGE"), "job": env.get("EXPERIMENT_JOB"),
        "factors": env_factors() or None, "role": env.get("EXPERIMENT_ROLE"), "control_of": env.get("EXPERIMENT_CONTROL_OF"),
        "hypothesis": env.get("EXPERIMENT_QUESTION"), "manifest_hash": env.get("EXPERIMENT_MANIFEST_HASH"),
        "spec_hash": env.get("EXPERIMENT_SPEC_HASH"),
    }
    block.update({k: v for k, v in (extra or {}).items() if v is not None})
    return {k: v for k, v in block.items() if v is not None}


def namespaced_config(config: Mapping[str, Any], prov: Mapping[str, Any], *, experiment: Mapping[str, Any] | None = None,
                      data: Mapping[str, Any] | None = None, tokenizer: Mapping[str, Any] | None = None,
                      model: Mapping[str, Any] | None = None, train: Mapping[str, Any] | None = None, argv: Sequence[str] | None = None,
                      log_dir: str | None = None) -> dict[str, Any]:
    """Add structured blocks to the flat config, storing colliding names as `run_<name>`."""
    git, slurm = prov.get("git") or {}, dict(prov.get("slurm") or {})
    log_dir = log_dir or os.environ.get("EXPERIMENT_LOG_DIR")
    if log_dir and slurm.get("job_name") and slurm.get("job_id"):
        slurm["stdout_path"] = f"{log_dir}/{slurm['job_name']}_{slurm['job_id']}.out"
    spec, lineage = prov.get("spec") or {}, prov.get("lineage") or {}
    blocks = {
        "experiment": experiment_block(experiment),
        "data": {k: v for k, v in {"spec_name": spec.get("name"), "spec_hash": spec.get("hash"), "role": spec.get("role"),
                                   "parts": spec.get("parts"), "lineage": lineage or None, **(data or {})}.items() if v is not None},
        "tokenizer": dict(tokenizer or {}), "model": dict(model or {}), "train": dict(train or {}),
        "code": {"commit": git.get("commit"), "branch": git.get("branch"), "dirty": git.get("dirty"), "untracked": git.get("untracked")},
        "slurm": slurm, "hardware": prov.get("hardware") or {}, "cmdline": " ".join(argv if argv is not None else sys.argv),
    }
    out = dict(config)
    for name, value in blocks.items():
        if value:
            out[f"run_{name}" if name in config else name] = value
    return out


def config_files(argv: Sequence[str] | None = None, extra: Iterable[str] = ()) -> list[str]:
    """Return the existing config and manifest files worth attaching to the run."""
    argv = list(argv if argv is not None else sys.argv)
    paths = [p for p in os.environ.get("EXPERIMENT_FILES", "").split(";") if p] + list(extra)
    paths += [argv[i + 1] for i, a in enumerate(argv[:-1]) if a in ("--config", "--data-spec")]
    seen: list[str] = []
    for p in paths:
        if p and os.path.isfile(p) and os.path.getsize(p) < 2_000_000 and p not in seen:
            seen.append(p)
    return seen


def attach_files(run: Any, paths: Iterable[str]) -> list[str]:
    """Upload small files to the run's Files tab, best-effort."""
    wb, done = raw_run(run), []
    for p in paths:
        try:
            if wb is not None:
                wb.save(os.path.abspath(p), base_path=os.path.dirname(os.path.abspath(p)), policy="now")
                done.append(p)
        except Exception:  # noqa: BLE001  attachments must never stop a job
            continue
    return done


def set_summary(run: Any, values: Mapping[str, Any]) -> None:
    """Update the run summary, skipping None and NaN values."""
    wb = raw_run(run)
    clean = {k: v for k, v in values.items() if v is not None and not (isinstance(v, float) and math.isnan(v))}
    if wb is not None and clean:
        try:
            wb.summary.update(clean)
        except Exception:  # noqa: BLE001
            pass


def set_final(run: Any, metrics: Mapping[str, Any], prefix: str = "final/") -> dict[str, Any]:
    """Write `final/<name>` summary keys and return what was written."""
    flat = {(k if k.startswith(prefix) else prefix + k): v for k, v in metrics.items()
            if isinstance(v, (int, float, str, bool)) and v is not None}
    set_summary(run, flat)
    return flat


def log_table(run: Any, key: str, columns: Sequence[str], rows: Sequence[Sequence[Any]], step: int | None = None, wandb_module: Any = None) -> None:
    """Log a wandb.Table at `key`; pass the eval's `step` so it lands in the same history row."""
    if not enabled(run) or not rows:
        return
    try:
        wandb = wandb_module or __import__("wandb")
        run.log({key: wandb.Table(columns=list(columns), data=[list(r) for r in rows])}, **({"step": step} if step is not None else {}))
    except Exception:  # noqa: BLE001
        pass


def distribution(values: Mapping[str, float] | Sequence[float], prefix: str) -> dict[str, float]:
    """Return min, percentiles, max, mean, std and n of per-language values under `prefix`."""
    vals = sorted(float(v) for v in (values.values() if isinstance(values, Mapping) else values) if v is not None and math.isfinite(float(v)))
    if not vals:
        return {}
    q = lambda p: vals[min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))]  # noqa: E731
    return {f"{prefix}/min": vals[0], f"{prefix}/p10": q(0.1), f"{prefix}/median": statistics.median(vals), f"{prefix}/p90": q(0.9),
            f"{prefix}/max": vals[-1], f"{prefix}/mean": statistics.fmean(vals), f"{prefix}/std": statistics.pstdev(vals), f"{prefix}/n": len(vals)}


def gpu_memory() -> dict[str, float]:
    """Return peak and current CUDA memory in GiB, if torch is imported and CUDA is up."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            gib = 1024 ** 3
            return {"perf/gpu_mem_alloc_gib": torch.cuda.memory_allocated() / gib, "perf/gpu_mem_peak_gib": torch.cuda.max_memory_allocated() / gib}
    except Exception:  # noqa: BLE001
        pass
    return {}


class Progress:
    """Wall-clock throughput and ETA tracker."""

    def __init__(self, total_steps: int | None, start_step: int = 0, clock: Callable[[], float] = time.monotonic) -> None:
        self.total, self.start_step, self.clock = total_steps, start_step, clock
        self.t0, self.last_t, self.last_step, self.tokens = clock(), clock(), start_step, 0

    def update(self, step: int, tokens: int | None = None) -> dict[str, float]:
        now = self.clock()
        out: dict[str, float] = {"perf/elapsed_h": (now - self.t0) / 3600}
        dt, ds = now - self.last_t, step - self.last_step
        if ds > 0 and dt > 0:
            out["perf/steps_per_s"] = ds / dt
            if tokens is not None:
                out["perf/tok_s"] = tokens / dt
        done = step - self.start_step
        if self.total and done > 0:
            out["perf/eta_hours"] = max(0.0, (now - self.t0) / done * (self.total - step) / 3600)
            out["perf/progress"] = min(1.0, step / self.total)
        self.last_t, self.last_step = now, step
        return out


class Anomalies:
    """Counter of non-finite losses and loss spikes above factor x EMA after warmup."""

    def __init__(self, factor: float = 3.0, warmup: int = 20, beta: float = 0.98) -> None:
        self.factor, self.warmup, self.beta = factor, warmup, beta
        self.ema: float | None = None
        self.n = self.nan = self.spikes = 0

    def update(self, loss: float) -> dict[str, float]:
        self.n += 1
        if not math.isfinite(loss):
            self.nan += 1
        else:
            if self.ema is not None and self.n > self.warmup and loss > self.factor * self.ema:
                self.spikes += 1
            self.ema = loss if self.ema is None else self.beta * self.ema + (1 - self.beta) * loss
        return {"anomaly/nan_steps": self.nan, "anomaly/loss_spikes": self.spikes}


class BestTracker:
    """Running best per key that reports only improvements."""

    def __init__(self, mode: str = "min") -> None:
        self.mode, self.best = mode, {}

    def update(self, values: Mapping[str, float]) -> dict[str, float]:
        out = {}
        for k, v in values.items():
            if v is None or not math.isfinite(v):
                continue
            if k not in self.best or (v < self.best[k] if self.mode == "min" else v > self.best[k]):
                self.best[k] = v
                out[f"best/{k}"] = v
        return out


def alert(run: Any, title: str, text: str) -> bool:
    """Send a wandb.alert only if WANDB_ALERTS=1 and return whether it was sent."""
    wb = raw_run(run)
    if wb is None or os.environ.get(ALERT_ENV) != "1":
        return False
    try:
        wb.alert(title=title, text=text)
        return True
    except Exception:  # noqa: BLE001
        return False


def probe_rows(tokenize: Callable[[bytes], list[bytes]], sentences: Sequence[tuple[str, str]] = PROBE_SENTENCES, step: int | None = None,
               ) -> list[list[Any]]:
    """Return segmentation rows for the fixed probe sentences."""
    rows = []
    for lang, text in sentences:
        raw = text.encode("utf-8")
        try:
            spans = tokenize(raw)
        except Exception:  # noqa: BLE001  a probe failure must not stop training
            continue
        shown = "|".join(s.decode("utf-8", errors="replace") for s in spans)
        rows.append([step, lang, text, shown, len(spans), len(raw) / max(1, len(spans))])
    return rows


PROBE_COLUMNS = ["step", "lang", "sentence", "segmentation", "n_spans", "bytes_per_span"]


def per_language_table(run: Any, key: str, per_lang: Mapping[str, Mapping[str, float]], step: int | None = None) -> None:
    """Build a table with one row per language and one column per metric."""
    cols = sorted({m for v in per_lang.values() for m in v})
    log_table(run, key, ["lang", *cols], [[lang, *[v.get(c) for c in cols]] for lang, v in sorted(per_lang.items())], step)


def add_wandb_args(parser: Any, force: bool = False) -> None:
    """Add --wandb-notes, --wandb-tags and --run-id to parsers with --use-wandb (or if forced)."""
    if "--use-wandb" not in parser._option_string_actions and not force:
        return
    for flag, kw in (("--wandb-notes", {"help": "default: auto-generated sentence"}),
                     ("--wandb-tags", {"help": "comma-separated extra tags"}),
                     ("--run-id", {"help": "lowercase alphanumeric, resumes if it exists (default: $WANDB_RUN_ID, else auto)"})):
        if flag not in parser._option_string_actions:
            parser.add_argument(flag, type=str, default=None, **kw)


def apply_wandb_args(args: Any) -> None:
    """Export the parsed W&B flags to the env vars that `tracking.init_run` reads."""
    notes, tags, run_id = (getattr(args, a, None) for a in ("wandb_notes", "wandb_tags", "run_id"))
    if notes:
        os.environ["WANDB_NOTES"] = notes
    if tags:
        os.environ["EXPERIMENT_TAGS"] = ";".join(t for t in tags.split(",") if t)
    if run_id and isinstance(run_id, str):
        os.environ["WANDB_RUN_ID"] = run_id


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else None


def tokenizer_eval_final(results: Mapping[str, Any]) -> dict[str, float]:
    """Return the `final/...` metrics of a tokenizer-eval result."""
    out: dict[str, Any] = {"compression": results.get("avg_compression"), "gini": results.get("gini"), "token_parity_spread": results.get("token_parity_spread")}
    morph = results.get("morphology") or {}
    out["med_heldout"] = _mean(m.get("med") for m in morph.values() if isinstance(m, Mapping))
    out["f1_heldout"] = _mean(m.get("consistency_f1") for m in morph.values() if isinstance(m, Mapping))
    out["morphscore"] = (results.get("morphscore") or {}).get("macro_mean")
    for part, res in (results.get("eval_parts") or {}).items():
        macro = res.get("macro") if isinstance(res, Mapping) else None
        if macro:
            out.update({"heldout_compression": macro.get("compression"), "oov_share": macro.get("oov_token_share"), "oov_byte_share": macro.get("oov_byte_share")})
        elif isinstance(res, Mapping) and "avg_compression" in res:
            out.update({f"compression_{part}": res["avg_compression"], f"gini_{part}": res.get("gini")})
    return {k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and math.isfinite(v)}


def log_tokenizer_eval(run: Any, results: Mapping[str, Any]) -> None:
    """Log final/ summary keys and a per-language table of a tokenizer eval."""
    if not enabled(run):
        return
    set_final(run, tokenizer_eval_final(results))
    per: dict[str, dict[str, float]] = {}
    for metric, key in (("compression", "per_lang_compression"), ("fertility", "fertility"), ("token_parity", "token_parity"), ("renyi", "renyi")):
        for lang, v in (results.get(key) or {}).items():
            per.setdefault(lang, {})[metric] = v
    for lang, m in (results.get("morphology") or {}).items():
        if isinstance(m, Mapping):
            per.setdefault(lang, {}).update(med=m.get("med"), consistency_f1=m.get("consistency_f1"))
    for lang, m in ((results.get("morphscore") or {}).get("per_language") or {}).items():
        if isinstance(m, Mapping) and m.get("morphscore") is not None:
            per.setdefault(lang, {})["morphscore"] = m["morphscore"]
    if per:
        per_language_table(run, "tables/per_language_eval", per)
    comp = results.get("per_lang_compression")
    if comp:
        run.log(distribution(comp, "eval/compression_dist"))


class LoopMonitor:
    """Per-loop step, ETA, anomaly, validation and `final/...` logging for a pretraining run."""

    def __init__(self, run: Any, total_steps: int, start_step: int = 0) -> None:
        self.run, self.total, self.progress = run, total_steps, Progress(total_steps, start_step)
        self.anomalies, self.best, self.last_loss, self.val = Anomalies(), BestTracker(), None, {}

    def train_extras(self, step: int, loss: float, tokens_seen: int | None = None) -> dict[str, float]:
        """Return the extra keys to merge into the train log dict."""
        self.last_loss = loss
        out = {"train/step": step, **self.anomalies.update(loss), **self.progress.update(step), **gpu_memory()}
        if tokens_seen is not None:
            out["train/tokens_seen"] = tokens_seen
        if not math.isfinite(loss):
            alert(self.run, "training loss is not finite", f"step {step}: loss={loss}")
        return out

    def log_val(self, step: int, val: Mapping[str, float]) -> None:
        """Log validation metrics, perplexity and best-so-far in one call and update the final summary."""
        if self.run is None:
            return
        flat = {f"val/{k}": float(v) for k, v in val.items() if isinstance(v, (int, float))}
        if "val/loss" in flat and flat["val/loss"] < 50:
            flat["val/ppl"] = math.exp(flat["val/loss"])
        flat.update(self.best.update({k: v for k, v in flat.items() if "loss" in k or "nll" in k}))
        self.run.log(flat, step=step)
        self.val = flat
        set_summary(self.run, {f"final/{k.replace('/', '_')}": v for k, v in flat.items() if not k.startswith("best/")})

    def finish(self, extra: Mapping[str, Any] | None = None) -> None:
        """Write the final training summary; call before `run.finish()`."""
        if self.run is None:
            return
        set_final(self.run, {"train_loss": self.last_loss, "nan_steps": self.anomalies.nan, "loss_spikes": self.anomalies.spikes,
                             "elapsed_h": self.progress.update(self.progress.last_step)["perf/elapsed_h"], **(extra or {})})


def log_tokenizer_train(run: Any, token_freq: Mapping[str, Mapping[bytes, int]], final_vocab: Any = None, eval_results: Mapping[str, Any] | None = None) -> None:
    """Log end-of-fit per-language compression stats, totals and `final/` keys."""
    if not enabled(run):
        return
    per, tot_b, tot_t = {}, 0, 0
    for lang, counter in token_freq.items():
        nb = sum(len(span) * n for span, n in counter.items())
        nt = sum(counter.values())
        tot_b, tot_t = tot_b + nb, tot_t + nt
        per[lang] = {"bytes": nb, "tokens": nt, "compression": nb / nt if nt else 0.0, "distinct_tokens": len(counter)}
    if not per:
        return
    per_language_table(run, "tables/per_language_train", per)
    comp = {lang: v["compression"] for lang, v in per.items()}
    run.log(distribution(comp, "train_fit/compression_dist"))
    final = {"num_languages": len(per), "train_bytes": tot_b, "train_tokens": tot_t, "compression_macro": statistics.fmean(comp.values()),
             "compression_pooled": tot_b / tot_t if tot_t else None, "compression_min": min(comp.values()), "compression_max": max(comp.values())}
    if final_vocab is not None:
        final["vocab_size"] = len(final_vocab)
    set_final(run, final)
    if eval_results:
        set_final(run, tokenizer_eval_final(eval_results))


_FAMILIES = ("blimp", "xnli", "xcopa", "lambada", "belebele", "sib200", "taxi1500", "ner", "pos")
_METRIC_PRIORITY = ("acc", "acc_norm", "macro_f1", "f1")
_LANG_SCRIPT = re.compile(r"([a-z]{3}_[A-Z][a-z]{3})")


def task_scores(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Return {task: score} from lm-eval or finetune style keys."""
    scores: dict[str, float] = {}
    for key, value in metrics.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            continue
        task, _, metric = key.rpartition("/")
        if not task and key.startswith("eval_") and key.endswith("_macro_f1"):
            task, metric = key[len("eval_"):-len("_macro_f1")] or "all", "macro_f1"
        if task and metric in _METRIC_PRIORITY and (task not in scores or _METRIC_PRIORITY.index(metric) < scores.get("_p_" + task, 99)):
            scores[task], scores["_p_" + task] = float(value), _METRIC_PRIORITY.index(metric)
    return {k: v for k, v in scores.items() if not k.startswith("_p_")}


def resource_split(per_lang: Mapping[str, float]) -> dict[str, float]:
    """Return mean scores of low-resource (Joshi level <= 2) and high-resource languages."""
    try:
        from common.data.languages import lang2tax

        codes = {k: (_LANG_SCRIPT.search(k) or [None, None])[1] for k in per_lang}
        levels, _ = lang2tax.load_resource_levels([c for c in codes.values() if c])
        low = [v for k, v in per_lang.items() if codes[k] in levels and levels[codes[k]] <= 2]
        high = [v for k, v in per_lang.items() if codes[k] in levels and levels[codes[k]] >= 3]
    except Exception:  # noqa: BLE001  taxonomy files missing: skip the split
        return {}
    return {**({"low": sum(low) / len(low)} if low else {}), **({"high": sum(high) / len(high)} if high else {})}


def eval_final_metrics(metrics: Mapping[str, Any], variant: str | None = None) -> dict[str, float]:
    """Return `final/<family>` means per benchmark family and low/high splits for per-language SIB."""
    scores = task_scores(metrics)
    out: dict[str, float] = {}
    variant = variant or os.environ.get("EXPERIMENT_EVAL_VARIANT") or "mean"
    for fam in _FAMILIES:
        vals = {t: v for t, v in scores.items() if t.lower().startswith(fam) or t.lower().startswith(f"{fam}_")}
        if vals:
            out[fam] = sum(vals.values()) / len(vals)
    sib = {t: v for t, v in scores.items() if "sib" in t.lower() or _LANG_SCRIPT.fullmatch(t)}
    if len(sib) > 1:
        out.update({f"sib_{variant}_{k}": v for k, v in resource_split(sib).items()})
    if not out and scores:
        out["task_mean"] = sum(scores.values()) / len(scores)
    return out


def log_eval_final(run: Any, payload: Mapping[str, Any], metrics: Mapping[str, Any] | None = None) -> None:
    """Log bits/byte or task-family results of a finished eval as `final/...` keys and tables, never raising."""
    if not enabled(run):
        return
    try:
        if "pooled_bits_per_byte" in payload:
            set_final(run, {"bpb_pooled": payload.get("pooled_bits_per_byte"), "bpb_mean": payload.get("mean_bits_per_byte"),
                            "bpb_max_over_min": payload.get("max_over_min"), "bpb_gini": payload.get("gini")})
            langs = payload.get("languages") or {}
            per_language_table(run, "tables/per_language_bpb", {k: {m: v.get(m) for m in ("bits_per_byte", "bytes", "targets", "nats")} for k, v in langs.items()})
            run.log(distribution({k: v["bits_per_byte"] for k, v in langs.items() if "bits_per_byte" in v}, "eval/bpb_dist"))
        flat = dict(metrics) if metrics is not None else {}
        if flat:
            set_final(run, eval_final_metrics(flat))
            scores = task_scores(flat)
            log_table(run, "tables/task_scores", ["task", "score"], sorted(scores.items()))
    except Exception:  # noqa: BLE001  summary extras must not fail an eval job
        pass
