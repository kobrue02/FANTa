"""Pretrain TransformerLM over packed token shards on one or several GPUs (DDP or FSDP2)."""

import contextlib
import dataclasses
import os
import time
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from common.training import lr_schedule
from common.wandb_utils import run_logging as wl

from systems.pretraining import model as lm_model
from systems.pretraining import data_history
from systems.pretraining import model_configs
from systems.pretraining import shard_dataset
from systems.pretraining import tokenizer_adapter


@dataclasses.dataclass
class TrainConfig:
    """Hyperparameters and paths for one pretraining run."""

    model_size: str = "small"  # key into model_configs.PRESETS
    shard_dir: str = ""  # output_dir of a data_prep.py run
    seq_len: int = 1024
    per_device_batch_size: int = 8
    grad_accum_steps: int = 1  # effective batch = per_device_batch_size * this * world_size
    total_steps: int = 10_000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_ratio: float = 0.02
    lr_scheduler_type: str = "cosine"
    min_lr_ratio: float = 0.0  # fraction of learning_rate
    log_steps: int = 10
    val_fraction: float = 0.05  # fraction of shards held out; 0 disables
    eval_interval: int = 1000  # in steps; 0 disables
    eval_iters: int = 50  # fixed validation batches per pass
    save_steps: int = 1000
    keep_last_n_checkpoints: int = 3
    output_dir: str = "checkpoints/pretrain"
    resume_from: str = ""  # "" starts fresh
    seed: int = 0
    device: str = ""  # "" auto-detects; ignored under DDP
    dtype: str = "bfloat16"
    num_workers: int = 4
    use_wandb: bool = False
    wandb_project: str = "pretraining"
    run_name: str = ""
    sharding: str = "ddp"  # "ddp" or "fsdp"
    compile: bool = False
    generate_interval: int = 0  # in steps; 0 disables
    generate_prompts: str = "The quick brown fox"  # comma-separated
    generate_max_new_tokens: int = 50
    vocab_json: str = ""  # needed only for manta/fanta
    lm_eval_interval_tokens: int = 0  # 0 disables
    lm_eval_tasks: str = "xnli,xcopa,blimp,lambada_multilingual"
    lm_eval_limit: int = 50  # examples per task
    lm_eval_num_fewshot: int = 8
    lm_eval_bootstrap_iters: int = 100
    loss_chunk_size: int = 0  # see ModelConfig.loss_chunk_size
    lineage_strict: str = "auto"  # "auto" is strict for v2 metas and warns for v1; true/false force
    data_spec: str = ""  # DataSpec YAML whose hash must match the shards'


def is_distributed() -> bool:
    return "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1


def setup_distributed(backend: str = "nccl") -> tuple[int, int, int, torch.device]:
    """Initialise the process group and return (rank, local_rank, world_size, device), before any CUDA allocation.

    Args:
        backend: "nccl" in production; any other value puts the model on CPU.
    """
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend=backend)
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size, torch.device(f"cuda:{local_rank}")
    return rank, local_rank, world_size, torch.device("cpu")


def wrap_fsdp(model: torch.nn.Module, param_dtype: torch.dtype, device: torch.device) -> torch.nn.Module:
    """Shard `model` with FSDP2, each TransformerBlock first, using an explicit DeviceMesh (mesh=None breaks on MPS)."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
    blocks = list(model.blocks)
    for block in blocks:
        fully_shard(block, mesh=mesh, mp_policy=mp_policy)
    # Prefetch overlaps the next block's all-gather with this block's forward.
    for i, block in enumerate(blocks[:-1]):
        block.set_modules_to_forward_prefetch([blocks[i + 1]])
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    return model


def _existing_checkpoints(output_dir: str) -> list[str]:
    """List the step_{N}.pt files in output_dir, oldest first, to seed checkpoint rotation."""
    if not os.path.isdir(output_dir):
        return []
    found = []
    for name in os.listdir(output_dir):
        if name.startswith("step_") and name.endswith(".pt"):
            try:
                step_num = int(name[len("step_") : -len(".pt")])
            except ValueError:
                continue
            found.append((step_num, os.path.join(output_dir, name)))
    return [path for _, path in sorted(found)]


def _split_train_val_shard_files(shard_files: list[str], val_fraction: float) -> tuple[list[str], list[str]]:
    """Split off about val_fraction of shards as validation, by a fixed stride rather than the language-skewed tail."""
    if val_fraction <= 0 or len(shard_files) < 2:
        return list(shard_files), []
    stride = max(round(1 / val_fraction), 2)
    val_files = shard_files[::stride]
    train_files = [f for i, f in enumerate(shard_files) if i % stride != 0]
    return train_files, val_files


def _autocast_ctx(device: torch.device, amp_dtype: torch.dtype, use_fsdp_mp: bool) -> contextlib.AbstractContextManager[Any]:
    """Return the autocast context for the forward pass.

    Args:
        use_fsdp_mp: True skips autocast because FSDP's MixedPrecisionPolicy already casts.
    """
    if use_fsdp_mp:
        return contextlib.nullcontext()
    return torch.autocast(
        device_type=device.type if device.type != "cpu" else "cpu",
        dtype=amp_dtype,
        enabled=amp_dtype != torch.float32,
    )


@torch.no_grad()
def validate(
    model: torch.nn.Module, val_loader: DataLoader, device: torch.device, amp_dtype: torch.dtype, use_fsdp_mp: bool = False
) -> float:
    """Average the loss over fixed validation batches.

    Args:
        use_fsdp_mp: True for an FSDP model, where every rank must call this.
    """
    was_training = model.training
    model.eval()
    total_loss = 0.0
    num_batches = 0
    for x, y in val_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _autocast_ctx(device, amp_dtype, use_fsdp_mp):
            _, loss = model(x, labels=y)
        total_loss += loss.item()
        num_batches += 1
    if was_training:
        model.train()
    return total_loss / num_batches if num_batches else float("nan")


def generate_samples(
    raw_model: lm_model.TransformerLM,
    adapter: tokenizer_adapter.TokenizerAdapter,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int,
) -> list[tuple[str, str]]:
    """Return [(prompt, continuation)] for each prompt.

    Args:
        raw_model: the unwrapped TransformerLM, since DDP does not proxy generate().
    """
    was_training = raw_model.training
    raw_model.eval()
    results = []
    for prompt in prompts:
        ids = adapter.encode(prompt)
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        generated = raw_model.generate(ids_tensor, max_new_tokens=max_new_tokens)
        new_ids = generated[0, len(ids):].tolist()
        text = adapter.decode(new_ids).decode("utf-8", errors="replace")
        results.append((prompt, text))
    if was_training:
        raw_model.train()
    return results


def periodic_lm_eval(
    model: torch.nn.Module,
    adapter: tokenizer_adapter.TokenizerAdapter,
    tasks: list[str],
    limit: int,
    num_fewshot: int,
    bootstrap_iters: int,
    device: torch.device,
) -> dict[str, Any] | None:
    """Run a small lm-eval subset on the model in training, returning None if it fails."""
    was_training = model.training
    model.eval()
    try:
        import lm_eval

        from systems.pretraining import lm_eval_adapter

        lm = lm_eval_adapter.ThesisLM(model=model, adapter=adapter, device=device)
        eval_results = lm_eval.simple_evaluate(
            model=lm, tasks=tasks, limit=limit, num_fewshot=num_fewshot,
            bootstrap_iters=bootstrap_iters, verbosity="ERROR",
        )
        return eval_results["results"]
    except Exception as e:  # noqa: BLE001
        print(f"periodic_lm_eval: skipping this round, run failed with {type(e).__name__}: {e}")
        return None
    finally:
        if was_training:
            model.train()


def _log_periodic_lm_eval(harness_results: dict[str, Any], step: int, total_steps: int, run: Any) -> None:
    """Print the periodic lm-eval result and log it to any active W&B run."""
    from systems.pretraining import cli_lm_eval

    flat = {f"lm_eval/{k}": v for k, v in cli_lm_eval._wandb_log_dict(harness_results).items()}
    headline = ", ".join(f"{k.removeprefix('lm_eval/')}={v:.3f}" for k, v in flat.items() if k.endswith("/acc"))
    print(f"[step {step:6d}/{total_steps}] lm_eval: {headline}")
    if run is not None:
        run.log(flat, step=step)


def _wandb_init_run(cfg: TrainConfig, output_dir: str, run_config: dict[str, Any], prov: Any = None) -> Any:
    """Start or resume the W&B run across resubmitted segments, via tracking.init_run if `prov` is given."""
    import wandb

    os.makedirs(output_dir, exist_ok=True)
    if prov is not None:
        return prov.start_wandb(cfg, run_config, output_dir)
    run_id_path = os.path.join(output_dir, "wandb_run_id.txt")
    run_id = None
    if os.path.exists(run_id_path):
        with open(run_id_path) as f:
            run_id = f.read().strip() or None

    run = wandb.init(  # type: ignore[attr-defined]
        project=cfg.wandb_project,
        name=cfg.run_name or None,
        id=run_id,
        resume="allow" if run_id else None,
        job_type="train",
    )
    run.config.update(run_config, allow_val_change=True)

    with open(run_id_path, "w") as f:
        f.write(run.id)
    return run


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    cfg: TrainConfig,
    vocab_size: int,
    is_main: bool = True,
) -> None:
    """Write model, optimizer, scheduler and config to `path`.

    Args:
        is_main: with FSDP every rank must call this, though only is_main writes.
    """
    if cfg.sharding == "fsdp":
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        model_state_dict = get_model_state_dict(model, options=options)
        optim_state_dict = get_optimizer_state_dict(model, optimizer, options=options)
        if not is_main:
            return
    else:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        model_state_dict = raw_model.state_dict()
        optim_state_dict = optimizer.state_dict()
    torch.save(
        {
            "step": step,
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": optim_state_dict,
            "scheduler_state_dict": scheduler.state_dict(),
            "config": dataclasses.asdict(cfg),
            "vocab_size": vocab_size,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    device: torch.device,
    cfg: TrainConfig,
    is_main: bool = True,
) -> int:
    """Restore model, optimizer and scheduler from `path` and return the saved step.

    Args:
        is_main: with FSDP every rank must call this, though only is_main reads.
    """
    if cfg.sharding == "fsdp":
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_model_state_dict,
            set_optimizer_state_dict,
        )

        ckpt = torch.load(path, map_location="cpu", weights_only=False) if is_main else None
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, cpu_offload=True)
        set_model_state_dict(model, ckpt["model_state_dict"] if is_main else {}, options=options)  # type: ignore[index]
        set_optimizer_state_dict(
            model, optimizer, ckpt["optimizer_state_dict"] if is_main else {}, options=options  # type: ignore[index]
        )
        payload = [ckpt["step"], ckpt["scheduler_state_dict"]] if is_main else [None, None]  # type: ignore[index]
        dist.broadcast_object_list(payload, src=0)
        step, scheduler_state = payload
        scheduler.load_state_dict(scheduler_state)
        return step  # type: ignore[return-value]

    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    raw_model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt["step"]


def train(cfg: TrainConfig) -> None:
    if cfg.sharding not in ("ddp", "fsdp"):
        raise ValueError(f"cfg.sharding must be 'ddp' or 'fsdp', got {cfg.sharding!r}")

    distributed = is_distributed()
    if distributed:
        rank, local_rank, world_size, device = setup_distributed()
        is_main = rank == 0
    else:
        rank, world_size = 0, 1
        device = torch.device(cfg.device) if cfg.device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        is_main = True

    torch.manual_seed(cfg.seed + rank)  # ShardedTokenDataset samples only from (seed, idx).

    prov = data_history.begin("pretrain", cfg)
    meta = shard_dataset.load_shard_meta(cfg.shard_dir)
    vocab_size = meta["vocab_size"]

    # Every rank runs generate_samples() under FSDP.
    generate_prompts = []
    adapter = None
    if cfg.generate_interval > 0 or cfg.lm_eval_interval_tokens > 0:
        # num_hash_buckets is a property of shard_dir's id space.
        adapter = tokenizer_adapter.TokenizerAdapter.load(
            meta["system"], meta["checkpoint"], vocab_json_path=cfg.vocab_json or None, device=device,
            num_hash_buckets=meta.get("hash_buckets", 0),
        )
    if cfg.generate_interval > 0:
        generate_prompts = [p for p in cfg.generate_prompts.split(",") if p]

    model_cfg = model_configs.get_preset(cfg.model_size)
    model_cfg.max_seq_len = max(model_cfg.max_seq_len, cfg.seq_len)
    if cfg.loss_chunk_size > 0:
        model_cfg.loss_chunk_size = cfg.loss_chunk_size
    model = lm_model.TransformerLM(model_cfg, vocab_size).to(device)
    model_params = model.num_parameters()
    effective_batch_size = cfg.per_device_batch_size * cfg.grad_accum_steps * world_size
    # Chinchilla suggests ~20 tokens/param; FLOPs are approximated as 6ND.
    planned_training_tokens = effective_batch_size * cfg.total_steps * cfg.seq_len
    tokens_per_param = planned_training_tokens / model_params if model_params else 0.0
    estimated_flops = 6 * model_params * planned_training_tokens
    tokens_per_step = effective_batch_size * cfg.seq_len
    lm_eval_interval_steps = (
        max(1, round(cfg.lm_eval_interval_tokens / tokens_per_step)) if cfg.lm_eval_interval_tokens > 0 else 0
    )
    if is_main:
        print(
            f"model_size={cfg.model_size} params={model_params:,} "
            f"vocab_size={vocab_size} (from {cfg.shard_dir}/shards_meta.json) "
            f"world_size={world_size}"
        )
        print(
            f"planned_training_tokens={planned_training_tokens:,} "
            f"tokens_per_param={tokens_per_param:.1f} (Chinchilla-optimal ~20) "
            f"estimated_flops={estimated_flops:.3e} (~6*N*D)"
        )
    amp_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    if distributed and cfg.sharding == "fsdp":
        model = wrap_fsdp(model, amp_dtype, device)
    elif distributed:
        # Safe: rope buffers are identical and immutable across ranks.
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)

    if cfg.compile:
        # In-place, since reassigning `model` breaks isinstance(DDP) checks.
        model.compile()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
        # CUDA only, and flaky with FSDP2 DTensors.
        fused=(device.type == "cuda" and cfg.sharding != "fsdp"),
    )
    scheduler = lr_schedule.build_lr_scheduler(
        optimizer, cfg.total_steps, cfg.warmup_ratio, cfg.lr_scheduler_type, cfg.min_lr_ratio
    )

    # Resolved before the dataset is built so the sample offset is known.
    start_step = 0
    if cfg.resume_from:
        start_step = load_checkpoint(cfg.resume_from, model, optimizer, scheduler, device, cfg, is_main=is_main)
        if is_main:
            print(f"resumed from {cfg.resume_from} at step {start_step}")

    # Split first so validation shards are never used for training.
    train_shard_files, val_shard_files = _split_train_val_shard_files(
        meta["shard_files"], cfg.val_fraction
    )
    if is_main:
        if val_shard_files:
            print(
                f"validation: {len(val_shard_files)}/{len(meta['shard_files'])} shards reserved, "
                f"evaluating {cfg.eval_iters} batches every {cfg.eval_interval} steps"
            )
        else:
            print("validation: disabled (val_fraction<=0 or too few shards to spare any)")

    samples_per_step = cfg.grad_accum_steps * cfg.per_device_batch_size
    total_samples = cfg.total_steps * samples_per_step
    samples_already_consumed = start_step * samples_per_step
    dataset = shard_dataset.ShardedTokenDataset(
        cfg.shard_dir,
        cfg.seq_len,
        num_samples=total_samples - samples_already_consumed,
        seed=cfg.seed + rank,
        index_offset=samples_already_consumed,
        shard_files=train_shard_files,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.per_device_batch_size,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )

    val_loader = None
    if val_shard_files:
        val_dataset = shard_dataset.ShardedTokenDataset(
            cfg.shard_dir,
            cfg.seq_len,
            num_samples=cfg.eval_iters * cfg.per_device_batch_size,
            seed=cfg.seed + 999_983,  # fixed, independent of rank and start_step
            shard_files=val_shard_files,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=cfg.per_device_batch_size, num_workers=0,
            pin_memory=device.type == "cuda",
        )

    run = None
    if cfg.use_wandb and is_main:
        import wandb  # noqa: F401

        run = _wandb_init_run(
            cfg, cfg.output_dir,
            {
                **dataclasses.asdict(cfg),
                "vocab_size": vocab_size,
                "model_params": model_params,
                "world_size": world_size,
                "effective_batch_size": effective_batch_size,
                "planned_training_tokens": planned_training_tokens,
                "tokens_per_param": tokens_per_param,
                "estimated_flops": estimated_flops,
            },
            prov,
        )

    if is_main:
        os.makedirs(cfg.output_dir, exist_ok=True)

    mon = wl.LoopMonitor(run, cfg.total_steps, start_step)
    model.train()
    data_iter = iter(loader)
    step = start_step
    t_last_log = time.time()
    tokens_since_log = 0
    overhead_since_log = 0.0
    saved_checkpoint_paths = _existing_checkpoints(cfg.output_dir) if is_main else []  # includes earlier restarts

    while step < cfg.total_steps:
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for micro_step in range(cfg.grad_accum_steps):
            x, y = next(data_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            is_last_micro_step = micro_step == cfg.grad_accum_steps - 1
            # Skip the gradient all-reduce until the last micro-step.
            if distributed and cfg.sharding == "fsdp":
                model.set_requires_gradient_sync(is_last_micro_step)
                sync_ctx = contextlib.nullcontext()
            elif distributed and not is_last_micro_step:
                sync_ctx = model.no_sync()
            else:
                sync_ctx = contextlib.nullcontext()
            with sync_ctx:
                with _autocast_ctx(device, amp_dtype, use_fsdp_mp=cfg.sharding == "fsdp"):
                    _, loss = model(x, labels=y)
                (loss / cfg.grad_accum_steps).backward()
            loss_accum += loss.item() / cfg.grad_accum_steps
            tokens_since_log += x.numel() * world_size

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        step += 1

        if is_main and step % cfg.log_steps == 0:
            dt = time.time() - t_last_log - overhead_since_log
            tok_per_sec = tokens_since_log / max(dt, 1e-9)
            lr = scheduler.get_last_lr()[0]
            print(
                f"[step {step:6d}/{cfg.total_steps}] loss={loss_accum:.4f} "
                f"grad_norm={float(grad_norm):.3f} lr={lr:.2e} tok/s={tok_per_sec:,.0f}"
            )
            if run is not None:
                run.log(
                    {
                        "train/loss": loss_accum,
                        "train/grad_norm": float(grad_norm),
                        "train/learning_rate": lr,
                        "train/tokens_per_second": tok_per_sec,
                        **mon.train_extras(step, loss_accum),
                    },
                    step=step,
                )
            t_last_log = time.time()
            tokens_since_log = 0
            overhead_since_log = 0.0

        if val_loader is not None and cfg.eval_interval and step % cfg.eval_interval == 0:
            _overhead_start = time.time()
            if cfg.sharding == "fsdp":
                # Every rank must call validate() together.
                val_loss = validate(model, val_loader, device, amp_dtype, use_fsdp_mp=True)
                if is_main:
                    print(f"[step {step:6d}/{cfg.total_steps}] val_loss={val_loss:.4f}")
                    if run is not None:
                        mon.log_val(step, {"loss": val_loss})
            else:
                # Gate on every rank so all reach barrier().
                if is_main:
                    raw_model_for_eval = model.module if isinstance(model, DistributedDataParallel) else model
                    val_loss = validate(raw_model_for_eval, val_loader, device, amp_dtype)
                    print(f"[step {step:6d}/{cfg.total_steps}] val_loss={val_loss:.4f}")
                    if run is not None:
                        mon.log_val(step, {"loss": val_loss})
                if distributed:
                    dist.barrier()
            overhead_since_log += time.time() - _overhead_start

        if generate_prompts and cfg.generate_interval and step % cfg.generate_interval == 0:
            _overhead_start = time.time()
            if cfg.sharding == "fsdp":
                samples = generate_samples(model, adapter, generate_prompts, device, cfg.generate_max_new_tokens)  # type: ignore[arg-type]
                if is_main:
                    for prompt, text in samples:
                        print(f"[step {step:6d}/{cfg.total_steps}] sample prompt={prompt!r} -> {text!r}")
                    if run is not None:
                        table = wandb.Table(columns=["prompt", "generated"], data=[[p, g] for p, g in samples])  # type: ignore[attr-defined]
                        run.log({"samples": table}, step=step)
            else:
                if is_main:
                    raw_model_for_generate = model.module if isinstance(model, DistributedDataParallel) else model
                    samples = generate_samples(
                        raw_model_for_generate, adapter, generate_prompts, device, cfg.generate_max_new_tokens  # type: ignore[arg-type]
                    )
                    for prompt, text in samples:
                        print(f"[step {step:6d}/{cfg.total_steps}] sample prompt={prompt!r} -> {text!r}")
                    if run is not None:
                        table = wandb.Table(columns=["prompt", "generated"], data=[[p, g] for p, g in samples])  # type: ignore[attr-defined]
                        run.log({"samples": table}, step=step)
                if distributed:
                    dist.barrier()
            overhead_since_log += time.time() - _overhead_start

        if lm_eval_interval_steps and step % lm_eval_interval_steps == 0:
            _overhead_start = time.time()
            lm_eval_task_list = [t.strip() for t in cfg.lm_eval_tasks.split(",") if t.strip()]
            # Every rank runs this; an is_main plus barrier() design crashed DDP runs.
            raw_model_for_lm_eval = model.module if isinstance(model, DistributedDataParallel) else model
            harness_results = periodic_lm_eval(
                raw_model_for_lm_eval, adapter, lm_eval_task_list, cfg.lm_eval_limit,  # type: ignore[arg-type]
                cfg.lm_eval_num_fewshot, cfg.lm_eval_bootstrap_iters, device,
            )
            if is_main and harness_results is not None:
                _log_periodic_lm_eval(harness_results, step, cfg.total_steps, run)
            overhead_since_log += time.time() - _overhead_start

        # Gathered collectively under FSDP.
        if cfg.save_steps and step % cfg.save_steps == 0 and (is_main or cfg.sharding == "fsdp"):
            _overhead_start = time.time()
            path = os.path.join(cfg.output_dir, f"step_{step}.pt")
            save_checkpoint(path, model, optimizer, scheduler, step, cfg, vocab_size, is_main=is_main)
            if is_main:
                prov.write(path, step)
                print(f"saved checkpoint to {path}")
                saved_checkpoint_paths.append(path)
                if cfg.keep_last_n_checkpoints > 0:
                    while len(saved_checkpoint_paths) > cfg.keep_last_n_checkpoints:
                        stale_path = saved_checkpoint_paths.pop(0)
                        os.remove(stale_path)
                        data_history.remove_sidecar(stale_path)
                        print(f"removed older checkpoint {stale_path} (keeping last {cfg.keep_last_n_checkpoints})")
            overhead_since_log += time.time() - _overhead_start

    if is_main or cfg.sharding == "fsdp":
        final_path = os.path.join(cfg.output_dir, "final.pt")
        save_checkpoint(final_path, model, optimizer, scheduler, step, cfg, vocab_size, is_main=is_main)
        if is_main:
            prov.write(final_path, step)
            print(f"training complete, saved final checkpoint to {final_path}")
            if run is not None:
                mon.finish()
                run.finish()

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
