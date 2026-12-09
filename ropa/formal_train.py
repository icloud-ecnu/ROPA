"""Fixed-budget BF16/FSDP research training with finite data, evaluation and resume.

Resume checkpoints contain Python pickle optimizer/RNG state: load only locally
produced trusted checkpoints. Same world size and wrapping are required.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import partial
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from .experiment_utils import global_batch, identity, plan, protected_exports, read, stage_spec, write
from .train import save_weights


def lr_multiplier(step, total, warmup, minimum):
    if step < warmup:
        return step / max(1, warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def sequence_indices(step, micro, rank, world, batch, accum, offset):
    first = offset + (step - 1) * world * batch * accum + micro * world * batch + rank * batch
    return list(range(first, first + batch))


def batch_from_tokens(tokens, indices, length, device):
    rows = [np.asarray(tokens[i*length:(i+1)*length], dtype=np.int64) for i in indices]
    if not rows or any(len(row) != length for row in rows):
        raise ValueError("Insufficient tokens; corpus repetition is disabled.")
    return torch.from_numpy(np.stack(rows)).to(device)


def append(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def optimizer_layout(optimizer):
    return [[p.numel() for p in group["params"]] for group in optimizer.param_groups]


def cleanup_checkpoints(folder, keep, protected):
    """Remove only this run's completed generated checkpoints/optimizer states."""
    entries = sorted((d for d in folder.glob("step-*") if (d / "complete.json").is_file()),
                     key=lambda d: read(d / "complete.json")["step"])
    resumable = [d for d in entries if read(d / "complete.json").get("resumable", True)]
    for d in resumable[:-keep]:
        if d.parent.resolve() != folder.resolve() or d.is_symlink():
            raise ValueError("Unsafe checkpoint cleanup path.")
        info = read(d / "complete.json")
        if info["step"] in protected:
            for rank in range(info["world_size"]):
                (d / f"state-rank{rank}.pt").unlink(missing_ok=True)
            info["resumable"] = False
            write(d / "complete.json", info)
        else:
            shutil.rmtree(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--stage", choices=["source", "zero_padding", "ropa", "target"], required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--stop-after", type=int, default=0, help="Stop at an absolute step, preserving the full LR schedule.")
    ap.add_argument("--attempt", default="local")
    ap.add_argument("--acknowledge-padding", action="store_true")
    ap.add_argument("--cpu-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    entered = time.perf_counter()
    p = plan(args.config)
    root = args.root.resolve()
    run = root / args.stage
    rank, world, local = (int(os.getenv(k, d)) for k, d in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if args.cpu_test:
        if world != 1:
            raise ValueError("CPU test is single-process only.")
        p["world_size"] = 1
        device, dtype = torch.device("cpu"), torch.float32
        torch.set_num_threads(1)
    else:
        if world != p["world_size"]:
            raise ValueError("This protocol requires exactly four ranks.")
        device, dtype = torch.device("cuda", local), torch.bfloat16
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 unavailable.")
        dist.init_process_group("nccl")
    distributed = world > 1

    def barrier():
        if distributed:
            dist.barrier(device_ids=[local])

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def reduce(value, op=dist.ReduceOp.SUM):
        tensor = torch.tensor(value, dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(tensor, op=op)
        return tensor.item()

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    spec = stage_spec(p, args.stage)
    manifest = read(root / "data/manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Data preparation is incomplete.")
    signature = identity(dict(plan=p, stage=args.stage, data=identity(manifest),
                              dtype=str(dtype), trainer_schema=1, world_size=world))
    start_step = 0
    timers = dict(train_seconds=0.0, evaluation_seconds=0.0, checkpoint_seconds=0.0, active_seconds=0.0)
    resumed = None
    if args.resume:
        resumed = read(args.resume / "complete.json")
        if resumed["signature"] != signature or not resumed.get("resumable", True):
            raise ValueError("Checkpoint/config/data/precision mismatch, or optimizer states were retired.")
        start_step, timers = resumed["step"], resumed["timers"]
        if any(not (args.resume / f"state-rank{i}.pt").is_file() for i in range(world)):
            raise ValueError("Missing optimizer/RNG shard.")
    if args.stop_after < 0 or (args.stop_after and args.stop_after <= start_step):
        raise ValueError("stop-after must exceed the resumed step (or be zero for a full run).")
    if start_step > spec["steps"]:
        raise ValueError("Checkpoint exceeds planned steps.")
    stop = min(spec["steps"], args.stop_after or spec["steps"])
    if rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        if (run / "run.json").exists():
            if not args.resume or read(run / "run.json")["signature"] != signature:
                raise ValueError("Existing run: explicit matching resume is required.")
        else:
            write(run / "run.json", dict(signature=signature, plan=p, stage=args.stage, spec=spec,
                  dtype=str(dtype), precision_policy="BF16 parameters/gradients/Adam moments; no FP32 master copy.",
                  world_size=world, global_batch_sequences=global_batch(p), data_manifest=manifest,
                  planned_input_tokens=spec["steps"]*global_batch(p)*p["sequence_length"],
                  model=str(args.model), cpu_test=args.cpu_test))
    barrier()
    torch.manual_seed(p["seed"])
    random.seed(p["seed"])
    np.random.seed(p["seed"])
    model_path = args.resume / "model" if args.resume else args.model
    cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
    cfg.use_cache = False
    padding = getattr(cfg, "ropa_expansion", {}).get("expansion_mode") == "pad"
    if padding and not args.acknowledge_padding:
        raise ValueError("Both padded expansion branches require --acknowledge-padding.")
    if spec["init"] == "random" and not args.resume:
        if hasattr(cfg, "ropa_expansion"):
            del cfg.ropa_expansion
        # Construct directly at BF16, avoiding four simultaneous FP32 11B models on the host.
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation="sdpa")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, config=cfg, torch_dtype=dtype,
                 attn_implementation="sdpa", low_cpu_mem_usage=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(root / "source-config", local_files_only=True)
    parameter_count = sum(v.numel() for v in model.parameters())
    if any(v.dtype != dtype for v in model.parameters()):
        raise ValueError("Unexpected parameter dtype.")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if distributed:
        # Wrap from CPU, moving/sharding layer by layer; never put a full FP32 model on one GPU.
        model = FSDP(model, auto_wrap_policy=partial(transformer_auto_wrap_policy,
                     transformer_layer_cls={LlamaDecoderLayer}), device_id=device,
                     mixed_precision=MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype),
                     sharding_strategy=ShardingStrategy.FULL_SHARD, use_orig_params=True,
                     limit_all_gathers=True, sync_module_states=True)
    else:
        model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], betas=(0.9, 0.95), eps=1e-8,
                                 weight_decay=p["weight_decay"], foreach=False)
    warmup = min(spec["steps"]-1, int(spec["steps"]*p["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_multiplier(
        s, spec["steps"], warmup, p["minimum_lr_fraction"]))
    if args.resume:
        # Trusted local checkpoint only. Adam tensors are local FSDP shards; topology must match.
        saved = torch.load(args.resume / f"state-rank{rank}.pt", map_location="cpu", weights_only=False)
        if saved["layout"] != optimizer_layout(optimizer):
            raise ValueError("FSDP optimizer shard layout changed; refusing unsafe resume.")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
    else:
        torch.manual_seed(p["seed"] + rank)
    train_tokens = np.memmap(root / "data/train.bin", dtype="<u4", mode="r")
    val_tokens = np.memmap(root / "data/validation.bin", dtype="<u4", mode="r")
    needed = (spec["offset_sequences"] + spec["steps"]*global_batch(p))*p["sequence_length"]
    if len(train_tokens) < needed or len(val_tokens) < p["validation_sequences"]*p["sequence_length"]:
        raise ValueError("Insufficient prepared tokens for the full declared budget.")
    if p["validation_sequences"] % world:
        raise ValueError("Validation sequence count must be divisible by world size.")
    attempt_dir = run / "attempts" / args.attempt
    if rank == 0:
        attempt_dir.mkdir(parents=True, exist_ok=True)
        write(attempt_dir / "loaded.json", dict(parameters=parameter_count, load_seconds=time.perf_counter()-entered,
              torch_version=torch.__version__, cuda_version=torch.version.cuda, resumed_from=str(args.resume),
              resume_step=start_step, dtype=str(dtype)))
    barrier()
    sync()
    segment_start = time.perf_counter()
    base_active = timers["active_seconds"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def active():
        return base_active + time.perf_counter() - segment_start

    def evaluate(step):
        sync()
        began = time.perf_counter()
        model.eval()
        local_losses = []
        with torch.no_grad():
            for i in range(rank, p["validation_sequences"], world):
                batch = batch_from_tokens(val_tokens, [i], p["sequence_length"], device)
                with amp():
                    loss = model(input_ids=batch, labels=batch).loss
                local_losses.append(float(loss))
        vals = torch.tensor(local_losses, device=device, dtype=torch.float64)
        if distributed:
            all_vals = [torch.empty_like(vals) for _ in range(world)]
            dist.all_gather(all_vals, vals)
            losses = torch.stack(all_vals, dim=1).flatten().tolist()
        else:
            losses = local_losses
        if not all(math.isfinite(v) for v in losses):
            raise ValueError("Non-finite validation loss.")
        sync()
        timers["evaluation_seconds"] += time.perf_counter()-began
        mean = sum(losses)/len(losses)
        if rank == 0:
            row = dict(step=step, loss=mean, perplexity=math.exp(mean) if mean < 80 else None,
                       sequence_losses=losses, predicted_tokens=len(losses)*(p["sequence_length"]-1),
                       train_seconds=timers["train_seconds"], active_seconds=active(), attempt=args.attempt)
            append(attempt_dir / "validation.jsonl", row)
            print(json.dumps({k:v for k,v in row.items() if k != "sequence_losses"}), flush=True)
        model.train()
        return mean

    def checkpoint(step):
        barrier()
        sync()
        began = time.perf_counter()
        folder = run / "checkpoints"
        name = [f".step-{step:08d}-{uuid.uuid4().hex[:8]}.partial" if rank == 0 else None]
        if distributed:
            dist.broadcast_object_list(name, src=0)
        temp = folder / name[0]
        if rank == 0:
            temp.mkdir(parents=True)
        barrier()
        save_weights(model, tokenizer, temp / "model", rank, distributed)
        state = dict(optimizer=cpu_tree(optimizer.state_dict()), scheduler=scheduler.state_dict(),
                     layout=optimizer_layout(optimizer), torch_rng=torch.get_rng_state(),
                     numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        torch.save(state, temp / f"state-rank{rank}.pt")
        del state
        barrier()
        sync()
        timers["checkpoint_seconds"] += time.perf_counter()-began
        timers["active_seconds"] = active()
        destination = folder / f"step-{step:08d}"
        if rank == 0:
            if destination.exists():
                raise FileExistsError(destination)
            write(temp / "complete.json", dict(step=step, signature=signature, world_size=world,
                  timers=timers.copy(), resumable=True, validation_loss=validation_loss,
                  data_next_sequence=spec["offset_sequences"]+step*global_batch(p)))
            temp.rename(destination)
            write(run / "latest.json", dict(checkpoint=str(destination), step=step))
            protected = protected_exports(p, args.stage)
            cleanup_checkpoints(folder, p["keep_resume_checkpoints"], protected)
            append(attempt_dir / "checkpoint-events.jsonl", dict(step=step, seconds=time.perf_counter()-began,
                                                                checkpoint=str(destination), active_seconds=active()))
        barrier()
        return destination

    validation_loss = evaluate(start_step)
    model.train()
    step_seconds = []
    last_checkpoint = args.resume  # Also permits finalizing an interrupted final export.
    for step in range(start_step+1, stop+1):
        sync()
        began = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        lr_used = optimizer.param_groups[0]["lr"]
        for micro in range(p["gradient_accumulation"]):
            ids = sequence_indices(step, micro, rank, world, p["micro_batch_size"],
                                   p["gradient_accumulation"], spec["offset_sequences"])
            batch = batch_from_tokens(train_tokens, ids, p["sequence_length"], device)
            # Intentionally synchronize each microbatch: no FSDP no_sync full-gradient retention.
            with amp():
                loss = model(input_ids=batch, labels=batch).loss
                (loss/p["gradient_accumulation"]).backward()
            loss_sum += loss.detach().float()/p["gradient_accumulation"]
        norm = model.clip_grad_norm_(1.) if distributed else torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        finite = torch.isfinite(loss_sum) & torch.isfinite(norm)
        if reduce(int(finite), dist.ReduceOp.MIN) != 1:
            raise FloatingPointError(f"Non-finite loss/gradient at step {step}; no optimizer update performed.")
        optimizer.step()
        scheduler.step()
        if step == start_step+1:
            for state in optimizer.state.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in state and state[key].dtype != dtype:
                        raise ValueError(f"Unexpected {key} dtype: {state[key].dtype}")
        mean_loss = reduce(float(loss_sum))/world
        sync()
        duration = reduce(time.perf_counter()-began, dist.ReduceOp.MAX)
        timers["train_seconds"] += duration
        step_seconds.append(duration)
        memory = [0., 0.]
        if device.type == "cuda":
            memory = [torch.cuda.max_memory_allocated(device)/2**30, torch.cuda.max_memory_reserved(device)/2**30]
        memory = [reduce(v, dist.ReduceOp.MAX) for v in memory]
        if rank == 0:
            row = dict(step=step, loss=mean_loss, grad_norm=float(norm), learning_rate=lr_used,
                       step_seconds=duration, train_seconds=timers["train_seconds"], active_seconds=active(),
                       input_tokens=step*global_batch(p)*p["sequence_length"],
                       predicted_tokens=step*global_batch(p)*(p["sequence_length"]-1),
                       tokens_per_second=global_batch(p)*p["sequence_length"]/duration,
                       max_rank_peak_allocated_gib=memory[0], max_rank_peak_reserved_gib=memory[1],
                       attempt=args.attempt)
            append(attempt_dir / "train.jsonl", row)
            if step <= 5 or step % 10 == 0 or step == stop:
                print(json.dumps(row), flush=True)
        if step % p["eval_every"] == 0 or step == stop:
            validation_loss = evaluate(step)
        matched_export = args.stage == "target" and step-p["source_steps"] in p["export_steps"]
        if step % p["save_every"] == 0 or step in p["export_steps"] or matched_export or step == stop:
            last_checkpoint = checkpoint(step)
    if rank == 0:
        finished = stop == spec["steps"]
        if finished:
            final = run / "final"
            if final.exists() or final.is_symlink():
                if not final.is_symlink() or final.resolve() != (last_checkpoint / "model").resolve():
                    raise FileExistsError(final)
            else:
                final.symlink_to(last_checkpoint.relative_to(run) / "model", target_is_directory=True)
        recent = step_seconds[10:] or step_seconds
        median_seconds = float(np.median(recent)) if recent else None
        summary = dict(status="complete" if finished else "paused", step=stop, planned_steps=spec["steps"],
                       checkpoint=str(last_checkpoint), final_model=str(run/"final") if finished else None,
                       signature=signature, timers={**timers, "active_seconds":active()},
                       final_validation_loss=validation_loss, median_step_seconds=median_seconds,
                       estimated_remaining_train_hours=(spec["steps"]-stop)*(median_seconds or 0)/3600,
                       note="ETA excludes evaluation/checkpoint/load overhead. Timers resume from saved prefix; "
                            "attempt logs also retain failed/replayed work. CPU test is not GPU validation.",
                       cpu_test=args.cpu_test)
        write(attempt_dir / "summary.json", summary)
        write(run / "summary.json", summary)
    barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
