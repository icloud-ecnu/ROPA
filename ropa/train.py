"""Portable fixed-step causal-LM training; no optimizer-state resume support."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import time
from functools import partial
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, MixedPrecision,
                                    ShardingStrategy, StateDictType, FullStateDictConfig)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from .data import PackedText, resolve_files


def save_weights(model, tokenizer, output, rank, distributed):
    if isinstance(model, FSDP):
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                 FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            state = model.state_dict()
        underlying = model.module
    else:
        underlying = model.module if isinstance(model, DDP) else model
        state = underlying.state_dict() if rank == 0 else None
    if rank == 0:
        underlying.save_pretrained(output, state_dict=state, safe_serialization=True)
        tokenizer.save_pretrained(output)
    if distributed:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF checkpoint, or configuration for --init random")
    parser.add_argument("--tokenizer", help="Defaults to model")
    parser.add_argument("--init", choices=["pretrained", "random"], default="pretrained")
    parser.add_argument("--data", nargs="+", required=True, help="UTF-8 line-document file globs")
    parser.add_argument("--output", required=True, help="New run directory")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seq-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=3, help="Sequences per GPU/microbatch")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save-every", type=int, default=0, help="0 saves final only")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--precision", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--distributed", choices=["ddp", "fsdp"], default="fsdp")
    parser.add_argument("--attention", choices=["eager", "sdpa"], default="sdpa")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--acknowledge-zero-padding", action="store_true",
                        help="Explicitly accept inactive added FFN units in the padded research construction")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_accum, args.log_every) < 1 or args.save_every < 0:
        parser.error("Steps, batch size, grad accumulation and log interval must be positive.")
    if args.warmup_steps < 0 or args.warmup_steps >= args.steps:
        parser.error("Require 0 <= warmup-steps < steps.")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory; refusing to overwrite {output}")
    paths = resolve_files(args.data)
    cfg = AutoConfig.from_pretrained(args.model)
    if cfg.model_type not in ("llama", "qwen2"):
        raise ValueError("Only Llama and Qwen2 are tested.")
    expansion = getattr(cfg, "ropa_expansion", {})
    if args.init == "pretrained" and expansion.get("expansion_mode") == "pad":
        if not args.acknowledge_zero_padding:
            raise ValueError("Padded added FFN units have zero gradients. Read docs/KNOWN_ISSUES.md "
                             "and pass --acknowledge-zero-padding to reproduce this construction.")
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    distributed = world > 1
    local = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    if args.device == "cuda":
        torch.cuda.set_device(device)
        if args.precision == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError("Selected GPU does not support bfloat16.")
    elif args.precision != "float32":
        raise ValueError("CPU smoke tests require --precision float32.")
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    # Same initialization on each rank; rank-specific dropout after wrapping.
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    dtype = torch.bfloat16 if args.precision == "bfloat16" else torch.float32
    cfg.use_cache = False
    if args.init == "random":
        # Random target uses architecture only, not the expansion provenance.
        if hasattr(cfg, "ropa_expansion"):
            del cfg.ropa_expansion
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation=args.attention).to(dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, config=cfg, torch_dtype=dtype,
                                                    attn_implementation=args.attention)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    if distributed and args.distributed == "fsdp":
        if device.type != "cuda":
            raise ValueError("FSDP launcher requires CUDA. Use --distributed ddp for CPU tests.")
        model = FSDP(model, auto_wrap_policy=partial(transformer_auto_wrap_policy,
                     transformer_layer_cls={LlamaDecoderLayer, Qwen2DecoderLayer}),
                     mixed_precision=MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype),
                     sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=device,
                     use_orig_params=True, limit_all_gathers=True)
    elif distributed:
        model = DDP(model, device_ids=[local] if device.type == "cuda" else None)
    torch.manual_seed(args.seed + rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .95),
                                 eps=1e-8, weight_decay=args.weight_decay, foreach=False)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.steps)
    loader = iter(DataLoader(PackedText(paths, tokenizer, args.seq_length, rank, world),
                            batch_size=args.batch_size, num_workers=0))
    if rank == 0:
        output.mkdir(parents=True)
        info = dict(vars(args), world_size=world,
                    global_batch_sequences=world * args.batch_size * args.grad_accum,
                    torch_version=torch.__version__,
                    checkpoint_scope="HF model/tokenizer only; optimizer and RNG states not saved")
        (output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    if distributed:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            batch = next(loader).to(device)
            # Avoid FSDP no_sync: it can retain unsharded gradients.
            sync = model.no_sync() if isinstance(model, DDP) and micro + 1 < args.grad_accum else nullcontext()
            amp = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" and dtype != torch.float32 else nullcontext()
            with sync, amp:
                loss = model(input_ids=batch, labels=batch).loss
                (loss / args.grad_accum).backward()
            loss_sum += loss.detach() / args.grad_accum
        if isinstance(model, FSDP):
            model.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            if distributed:
                dist.all_reduce(loss_sum)
            row = dict(step=step, loss=loss_sum.item() / world,
                       elapsed_seconds=time.perf_counter() - started, learning_rate=scheduler.get_last_lr()[0])
            if rank == 0:
                print(json.dumps(row), flush=True)
                with (output / "train.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
        if args.save_every and step % args.save_every == 0 and step != args.steps:
            save_weights(model, tokenizer, output / f"checkpoint-{step}", rank, distributed)
    save_weights(model, tokenizer, output / "final", rank, distributed)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

