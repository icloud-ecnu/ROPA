"""Shared utilities for the four-run research protocol (no training on import)."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def plan(path):
    p = read(path)
    for key in ("world_size", "sequence_length", "micro_batch_size", "gradient_accumulation",
                "source_steps", "continuation_steps", "target_scratch_steps", "validation_sequences",
                "eval_every", "save_every", "keep_resume_checkpoints", "shuffle_buffer"):
        if not isinstance(p[key], int) or p[key] < 1:
            raise ValueError(f"Invalid positive integer: {key}")
    if p["target_head_dim"] != 212 or p["world_size"] != 4:
        raise ValueError("This protocol is specifically for head dimension 212 and four GPUs.")
    if p["sequence_length"] < 2 or p["validation_sequences"] % p["world_size"]:
        raise ValueError("Sequence length must exceed one; validation count must be divisible by four.")
    if any(not isinstance(s, int) or s < 1 for s in p["export_steps"]):
        raise ValueError("Export steps must be positive integers.")
    if p["target_scratch_steps"] != p["source_steps"] + p["continuation_steps"]:
        raise ValueError("Target-scratch steps must equal source plus continuation for the token-budget comparison.")
    if not 0 <= p["warmup_fraction"] < 1 or not 0 < p["minimum_lr_fraction"] <= 1:
        raise ValueError("Invalid schedule fractions.")
    for key in ("source_lr", "continuation_lr", "target_scratch_lr"):
        if p[key] <= 0:
            raise ValueError(f"Invalid learning rate: {key}")
    return p


def global_batch(p):
    return p["world_size"] * p["micro_batch_size"] * p["gradient_accumulation"]


def protected_exports(p, stage):
    steps = set(p["export_steps"]) if stage != "source" else set()
    if stage == "target":
        steps |= {p["source_steps"]+s for s in p["export_steps"] if s <= p["continuation_steps"]}
    return steps


def stage_spec(p, stage):
    gb = global_batch(p)
    if stage == "source":
        return dict(steps=p["source_steps"], lr=p["source_lr"], offset_sequences=0, init="random")
    if stage == "target":
        return dict(steps=p["target_scratch_steps"], lr=p["target_scratch_lr"], offset_sequences=0, init="random")
    if stage not in ("zero_padding", "ropa"):
        raise ValueError(stage)
    return dict(steps=p["continuation_steps"], lr=p["continuation_lr"],
                offset_sequences=p["source_steps"] * gb, init="pretrained")


def parameter_count(cfg):
    h, f, n = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
    d = h // cfg.num_attention_heads
    kv = cfg.num_key_value_heads * d
    return 2 * cfg.vocab_size * h + n * (2*h*h + 2*h*kv + 3*h*f + 2*h) + h


def checkpoint_files(folder):
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    names = sorted(set(read(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    files = [folder / "config.json"] + [folder / name for name in names]
    if not all(f.is_file() and f.stat().st_size for f in files):
        raise ValueError(f"Incomplete model checkpoint: {folder}")
    return files


def execute(command, log):
    command = list(map(str, command))
    print(shlex.join(command), flush=True)
    started = time.monotonic()
    with Path(log).open("a") as f:
        child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            code = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if code:
        raise RuntimeError(f"Command exited {code}; see {log}")
    return time.monotonic() - started
