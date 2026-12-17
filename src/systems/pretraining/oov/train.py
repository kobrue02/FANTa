"""Pretraining loop for FantaWithByteDecoderModel over shards prepped with --oov-bytes-cap."""

import contextlib
import dataclasses
import math
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from common.training import lr_schedule
from common.wandb_utils import run_logging as wl

from systems.pretraining import data_history
from systems.pretraining import model_configs
from systems.pretraining import shard_dataset
from systems.pretraining import tokenizer_adapter
from systems.pretraining import train as train_module
from systems.pretraining.oov import dataset as oov_dataset
from systems.pretraining.oov import model as model_oov
from systems.pretraining.train import TrainConfig


@dataclasses.dataclass
class TrainOovConfig(TrainConfig):
    """TrainConfig plus byte encoder/decoder settings; span_cap comes from shards_meta.json."""

    oov_weight: float = 1.0
    encoder_dim: int = 256
    encoder_layers: int = 2
    encoder_heads: int = 4
    decoder_dim: int = 512
    decoder_layers: int = 4
    decoder_heads: int = 8
    chunk_spans: int = 4096
    chunk_positions: int = 16384


def byte_decoder_config(cfg: TrainOovConfig, span_cap: int) -> model_oov.ByteDecoderConfig:
    return model_oov.ByteDecoderConfig(
        span_cap=span_cap, encoder_dim=cfg.encoder_dim, encoder_layers=cfg.encoder_layers,
        encoder_heads=cfg.encoder_heads, decoder_dim=cfg.decoder_dim, decoder_layers=cfg.decoder_layers,
        decoder_heads=cfg.decoder_heads, oov_weight=cfg.oov_weight, chunk_spans=cfg.chunk_spans,
        chunk_positions=cfg.chunk_positions,
    )


def build_model(cfg: TrainOovConfig, meta: shard_dataset.ShardMeta) -> model_oov.FantaWithByteDecoderModel:
    """Build the trunk as train.train() does, plus byte modules sized from cfg and the shard meta."""
    model_cfg = model_configs.get_preset(cfg.model_size)
    model_cfg.max_seq_len = max(model_cfg.max_seq_len, cfg.seq_len)
    if cfg.loss_chunk_size > 0:
        model_cfg.loss_chunk_size = cfg.loss_chunk_size
    bd = byte_decoder_config(cfg, int(meta["oov_bytes_cap"]))
    return model_oov.FantaWithByteDecoderModel(model_cfg, meta["vocab_size"], int(meta["oov_id"]), bd)


def load_oov_model(checkpoint_path: str, shard_dir: str, device: str = "cpu") -> model_oov.FantaWithByteDecoderModel:
    """Rebuild the model from a train_oov checkpoint and its shard_dir's meta."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    fields = {f.name for f in dataclasses.fields(TrainOovConfig)}
    cfg = TrainOovConfig(**{k: v for k, v in ckpt["config"].items() if k in fields})
    model = build_model(cfg, shard_dataset.load_shard_meta(shard_dir))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def byte_length_table(vocab_json: str, meta: shard_dataset.ShardMeta, device: torch.device) -> torch.Tensor:
    """Return each id's byte length, with 0 for eos and the OOV id."""
    id_to_bytes, _ = tokenizer_adapter.TokenizerAdapter._span_id_space(vocab_json, meta.get("hash_buckets", 0))
    table = torch.tensor([len(b) for b in id_to_bytes] + [0], dtype=torch.float64)
    if len(table) != meta["vocab_size"]:
        raise ValueError(f"{vocab_json} yields vocab_size {len(table)}, shard meta says {meta['vocab_size']}")
    return table.to(device)


@torch.no_grad()
def validate_oov(
    model: torch.nn.Module, val_loader: DataLoader, device: torch.device, amp_dtype: torch.dtype,
    lengths: torch.Tensor | None = None,
) -> dict[str, float]:
    """Return pooled validation losses, plus bits_per_byte when `lengths` (byte_length_table) is given."""
    was_training = model.training
    model.eval()
    tok_nll = byte_nll = target_bytes = 0.0
    byte_count = tokens = 0
    weight = getattr(model, "bd").oov_weight
    for batch in val_loader:
        x, y, sb, sl, idx = (t.to(device, non_blocking=True) for t in batch)
        with train_module._autocast_ctx(device, amp_dtype, False):
            out = model(x, y, sb, sl, idx)
        n = int((y != -100).sum())
        tok_nll += float(out.token_loss) * n
        byte_nll += float(out.oov_byte_nll)
        byte_count += out.oov_byte_count
        tokens += n
        if lengths is not None:
            tgt = idx[:, 1:]
            b, t = torch.nonzero(tgt >= 0, as_tuple=True)
            target_bytes += float(lengths[y].sum()) + float(sl[b, tgt[b, t]].sum())
    if was_training:
        model.train()
    result = {
        "loss": (tok_nll + weight * byte_nll) / max(tokens, 1), "token_loss": tok_nll / max(tokens, 1),
        "oov_byte_nll_per_symbol": byte_nll / max(byte_count, 1),
    }
    if lengths is not None and target_bytes:
        result["bits_per_byte"] = (tok_nll + byte_nll) / math.log(2) / target_bytes
    return result


def _check_supported(cfg: TrainOovConfig) -> None:
    if cfg.sharding != "ddp":
        raise ValueError("train_oov supports sharding='ddp' only (FSDP wrapping of the byte modules is not done)")
    if cfg.generate_interval > 0 or cfg.lm_eval_interval_tokens > 0:
        raise ValueError("generate_interval / lm_eval_interval_tokens are not supported yet (no OOV-aware adapters)")
    if cfg.compile:
        raise ValueError("compile=True is not supported: variable-length span chunks would recompile constantly")


def train_oov(cfg: TrainOovConfig) -> None:
    _check_supported(cfg)
    distributed = train_module.is_distributed()
    if distributed:
        rank, local_rank, world_size, device = train_module.setup_distributed()
        is_main = rank == 0
    else:
        rank, world_size = 0, 1
        device = torch.device(cfg.device) if cfg.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True
    torch.manual_seed(cfg.seed + rank)
    # The cuDNN attention backend failed on one of the span decoder's varying shapes (2.6B run, step 870).
    torch.backends.cuda.enable_cudnn_sdp(False)

    prov = data_history.begin("pretrain", cfg)
    meta = shard_dataset.load_shard_meta(cfg.shard_dir)
    if not meta.get("oov_bytes_cap"):
        raise SystemExit(f"{cfg.shard_dir} was not prepped with --oov-bytes-cap; use train.py for it")
    vocab_size = meta["vocab_size"]
    lengths = byte_length_table(cfg.vocab_json, meta, device) if cfg.vocab_json else None

    model = build_model(cfg, meta).to(device)
    n_params = model.num_parameters()
    model_params = sum(n_params.values())
    effective_batch_size = cfg.per_device_batch_size * cfg.grad_accum_steps * world_size
    planned_training_tokens = effective_batch_size * cfg.total_steps * cfg.seq_len
    if is_main:
        print(f"model_size={cfg.model_size} params={n_params} total={model_params:,} vocab_size={vocab_size} "
              f"oov_id={meta['oov_id']} span_cap={meta['oov_bytes_cap']} world_size={world_size}")
        print(f"planned_training_tokens={planned_training_tokens:,}"
              + ("" if lengths is not None else " (no --vocab-json: bits_per_byte will not be logged)"))
    amp_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    if distributed:
        # A batch with no OOV tokens never touches the byte modules.
        model = DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False, find_unused_parameters=True,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    scheduler = lr_schedule.build_lr_scheduler(
        optimizer, cfg.total_steps, cfg.warmup_ratio, cfg.lr_scheduler_type, cfg.min_lr_ratio
    )
    start_step = 0
    if cfg.resume_from:
        start_step = train_module.load_checkpoint(cfg.resume_from, model, optimizer, scheduler, device, cfg, is_main=is_main)
        if is_main:
            print(f"resumed from {cfg.resume_from} at step {start_step}")

    train_files, val_files = train_module._split_train_val_shard_files(meta["shard_files"], cfg.val_fraction)
    samples_per_step = cfg.grad_accum_steps * cfg.per_device_batch_size
    consumed = start_step * samples_per_step
    dataset = oov_dataset.OovShardedTokenDataset(
        cfg.shard_dir, cfg.seq_len, num_samples=cfg.total_steps * samples_per_step - consumed,
        seed=cfg.seed + rank, index_offset=consumed, shard_files=train_files,
    )
    loader = DataLoader(
        dataset, batch_size=cfg.per_device_batch_size, num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda", collate_fn=oov_dataset.collate_oov,
    )
    val_loader = None
    if val_files:
        val_dataset = oov_dataset.OovShardedTokenDataset(
            cfg.shard_dir, cfg.seq_len, num_samples=cfg.eval_iters * cfg.per_device_batch_size,
            seed=cfg.seed + 999_983, shard_files=val_files,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=cfg.per_device_batch_size, num_workers=0,
            pin_memory=device.type == "cuda", collate_fn=oov_dataset.collate_oov,
        )

    run = None
    if cfg.use_wandb and is_main:
        run = train_module._wandb_init_run(
            cfg, cfg.output_dir,
            {**dataclasses.asdict(cfg), "vocab_size": vocab_size, "model_params": model_params,
             "model_params_by_part": n_params, "world_size": world_size, "effective_batch_size": effective_batch_size,
             "planned_training_tokens": planned_training_tokens, "oov_bytes_cap": meta["oov_bytes_cap"]},
            prov,
        )
    if is_main:
        os.makedirs(cfg.output_dir, exist_ok=True)

    mon = wl.LoopMonitor(run, cfg.total_steps, start_step)
    model.train()
    data_iter = iter(loader)
    step = start_step
    t_last_log, tokens_since_log, overhead = time.time(), 0, 0.0
    saved_paths = train_module._existing_checkpoints(cfg.output_dir) if is_main else []

    while step < cfg.total_steps:
        optimizer.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "token_loss": 0.0, "byte_nll_per_symbol": 0.0, "oov_target_share": 0.0}
        for micro_step in range(cfg.grad_accum_steps):
            x, y, sb, sl, idx = (t.to(device, non_blocking=True) for t in next(data_iter))
            last_micro = micro_step == cfg.grad_accum_steps - 1
            sync_ctx = model.no_sync() if distributed and not last_micro else contextlib.nullcontext()
            with sync_ctx:
                with train_module._autocast_ctx(device, amp_dtype, use_fsdp_mp=False):
                    out = model(x, y, sb, sl, idx)
                (out.loss / cfg.grad_accum_steps).backward()
            k = 1.0 / cfg.grad_accum_steps
            acc["loss"] += out.loss.item() * k
            acc["token_loss"] += out.token_loss.item() * k
            acc["byte_nll_per_symbol"] += out.oov_byte_nll.item() / max(out.oov_byte_count, 1) * k
            acc["oov_target_share"] += out.num_oov_targets / y.numel() * k
            tokens_since_log += x.numel() * world_size

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        step += 1

        if is_main and step % cfg.log_steps == 0:
            dt = time.time() - t_last_log - overhead
            tok_per_sec = tokens_since_log / max(dt, 1e-9)
            lr = scheduler.get_last_lr()[0]
            print(f"[step {step:6d}/{cfg.total_steps}] loss={acc['loss']:.4f} token_loss={acc['token_loss']:.4f} "
                  f"byte_nll/sym={acc['byte_nll_per_symbol']:.3f} oov_targets={acc['oov_target_share']:.1%} "
                  f"grad_norm={float(grad_norm):.3f} lr={lr:.2e} tok/s={tok_per_sec:,.0f}")
            if run is not None:
                run.log({"train/loss": acc["loss"], "train/token_loss": acc["token_loss"],
                         "train/oov_byte_nll_per_symbol": acc["byte_nll_per_symbol"],
                         "train/oov_target_share": acc["oov_target_share"], "train/grad_norm": float(grad_norm),
                         "train/learning_rate": lr, "train/tokens_per_second": tok_per_sec,
                         **mon.train_extras(step, acc["loss"])}, step=step)
            t_last_log, tokens_since_log, overhead = time.time(), 0, 0.0

        if val_loader is not None and cfg.eval_interval and step % cfg.eval_interval == 0:
            t0 = time.time()
            if is_main:
                raw = model.module if isinstance(model, DistributedDataParallel) else model
                val = validate_oov(raw, val_loader, device, amp_dtype, lengths)
                print(f"[step {step:6d}/{cfg.total_steps}] " + " ".join(f"val_{k}={v:.4f}" for k, v in val.items()))
                if run is not None:
                    mon.log_val(step, val)
            if distributed:
                dist.barrier()
            overhead += time.time() - t0

        if cfg.save_steps and step % cfg.save_steps == 0 and is_main:
            t0 = time.time()
            path = os.path.join(cfg.output_dir, f"step_{step}.pt")
            train_module.save_checkpoint(path, model, optimizer, scheduler, step, cfg, vocab_size, is_main=True)
            prov.write(path, step)
            print(f"saved checkpoint to {path}")
            saved_paths.append(path)
            while cfg.keep_last_n_checkpoints > 0 and len(saved_paths) > cfg.keep_last_n_checkpoints:
                stale = saved_paths.pop(0)
                os.remove(stale)
                data_history.remove_sidecar(stale)
                print(f"removed older checkpoint {stale} (keeping last {cfg.keep_last_n_checkpoints})")
            overhead += time.time() - t0

    if is_main:
        final_path = os.path.join(cfg.output_dir, "final.pt")
        train_module.save_checkpoint(final_path, model, optimizer, scheduler, step, cfg, vocab_size, is_main=True)
        prov.write(final_path, step)
        print(f"training complete, saved final checkpoint to {final_path}")
        if run is not None:
            mon.finish()
            run.finish()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()

