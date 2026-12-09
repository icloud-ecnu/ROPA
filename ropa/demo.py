"""Five-entry TinyLlama/C4 workflow. This module never runs on import."""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def complete_checkpoint(path):
    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    files = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    return bool(files) and all((path / f).is_file() and (path / f).stat().st_size > 0 for f in files)


def execute(command, log):
    import shlex
    print("Running:", shlex.join(list(map(str, command))), flush=True)
    started = time.monotonic()
    with Path(log).open("a") as handle:
        child = subprocess.Popen(list(map(str, command)), cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            result = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if result:
        raise RuntimeError(f"Command failed ({result}). See {log}; existing files are retained.")
    return time.monotonic() - started


def prepare(args):
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    work = args.work_dir
    marker = work / "prepared.json"
    if marker.exists():
        if read(marker)["documents"] != args.documents:
            raise ValueError("Data budget changed. Use a new DEMO_DIR.")
        validate_data(work)
        if not (work / "source-config/config.json").exists() or not (work / "target-config/config.json").exists():
            raise ValueError("Prepared configuration is missing; use a new DEMO_DIR.")
        print(f"Already prepared: {work}. No training launched.")
        return
    if (work / "data").exists():
        raise ValueError("An unfinished preparation exists. Use a new DEMO_DIR; no files will be removed.")
    request = work / "model-request.json"
    info = read(request) if request.exists() else dict(repo_id=MODEL_ID, revision=HfApi().model_info(MODEL_ID).sha)
    write(request, info)
    assets = work / "model-assets"
    snapshot_download(MODEL_ID, revision=info["revision"], local_dir=assets, max_workers=2,
                      allow_patterns=["config.json", "tokenizer.json", "tokenizer.model",
                                      "tokenizer_config.json", "special_tokens_map.json"])
    cfg = AutoConfig.from_pretrained(assets, local_files_only=True)
    if (cfg.model_type, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers,
            cfg.num_attention_heads, cfg.num_key_value_heads) != ("llama", 2048, 5632, 22, 32, 4):
        raise ValueError("Unexpected TinyLlama architecture; refusing to use a different model silently.")
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    source = work / "source-config"
    target = work / "target-config"
    cfg.save_pretrained(source)
    tokenizer.save_pretrained(source)
    target_cfg = copy.deepcopy(cfg)
    target_cfg.hidden_size *= 2
    target_cfg.intermediate_size *= 2
    if hasattr(target_cfg, "head_dim"):
        target_cfg.head_dim = 128
    target_cfg.tie_word_embeddings = False
    target_cfg.save_pretrained(target)
    tokenizer.save_pretrained(target)
    elapsed = execute([sys.executable, "-m", "ropa.prepare_c4", "--output", work / "data",
                       "--max-documents", args.documents, "--tokenizer", source,
                       "--progress-every", 64], work / "prepare-data.log")
    write(marker, dict(model=info, documents=args.documents, source_head_dim=64, target_head_dim=128,
                       data_seconds=elapsed, note="Real architecture/tokenizer and C4; no pretrained weights downloaded."))
    print(f"Preparation complete: {work}. Next: bash scripts/demo/01_source_scratch.sh")


def validate_data(work):
    manifest = read(work / "data/manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("C4 preparation is incomplete.")
    for shard in manifest["shards"]:
        path = work / "data" / shard["file"]
        if not path.is_file():
            raise ValueError(f"Missing data shard: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != shard["sha256"]:
            raise ValueError(f"Missing or modified data shard: {path}")
    return manifest


def choose_gpus(selection):
    indices = selection.split(",")
    if len(indices) < 2 or len(set(indices)) != len(indices) or any(not i.isdigit() for i in indices):
        raise ValueError("GPUS must contain at least two distinct nvidia-smi indices, e.g. 0,1 or 0,1,5.")
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], text=True)
    rows = {row[0].strip(): [v.strip() for v in row] for row in csv.reader(output.splitlines())}
    chosen = []
    for i in indices:
        if i not in rows:
            raise ValueError(f"GPU {i} is unavailable.")
        row = rows[i]
        if float(row[3]) > 1024 or float(row[4]) - float(row[3]) < 20 * 1024:
            raise ValueError(f"GPU {i} is busy or has less than 20 GiB free. Choose idle GPUs.")
        chosen.append(row)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(row[1] for row in chosen)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return chosen


def train(args):
    work = args.work_dir
    if not (work / "prepared.json").is_file():
        raise ValueError("Run scripts/demo/00_prepare.sh first, using the same DEMO_DIR.")
    manifest = validate_data(work)
    output = work / f"{args.stage}-train"
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}. Choose a new DEMO_DIR for a fresh experiment.")
    source = (args.source_checkpoint or work / "source-train/final").expanduser().resolve()
    if args.stage in ("zero_padding", "ropa") and not complete_checkpoint(source):
        raise ValueError(f"Source checkpoint missing/incomplete: {source}. Run 01_source_scratch.sh first, "
                         "or set SOURCE_CHECKPOINT to a trained local TinyLlama-1.1B checkpoint.")
    if args.stage in ("zero_padding", "ropa"):
        expected = read(work / "source-config/config.json")
        actual = read(source / "config.json")
        fields = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
                  "num_attention_heads", "num_key_value_heads", "vocab_size", "rope_theta")
        if any(actual.get(k) != expected.get(k) for k in fields):
            raise ValueError("Source checkpoint architecture does not match the prepared TinyLlama configuration.")
    needed_gib = 6 if args.stage == "source" else (12 if args.stage == "target" else 30)
    free_gib = shutil.disk_usage(work).free / 2**30
    if free_gib < needed_gib:
        raise ValueError(f"Only {free_gib:.1f} GiB disk free. Reserve at least {needed_gib} GiB for this stage.")
    devices = choose_gpus(args.gpus)
    # Set CUDA visibility before importing torch/transformers.
    from transformers import AutoTokenizer
    from ropa.data import PackedText, resolve_files
    tokenizer = AutoTokenizer.from_pretrained(work / "source-config", local_files_only=True)
    paths = resolve_files([str(work / "data/c4-*.txt")])
    for rank in range(len(devices)):
        next(iter(PackedText(paths, tokenizer, args.seq_length, rank, len(devices))))
    input_tokens = args.steps * len(devices) * args.seq_length
    print(f"C4 tokens available: {manifest['tokens']}; planned input tokens: {input_tokens}.")
    if manifest["tokens"] < input_tokens:
        print("Small corpus will be repeated. This is only a workflow test.")
    expansion_seconds = 0.0
    if args.stage in ("source", "target"):
        model = work / f"{args.stage}-config"
        init = "random"
    else:
        model = work / f"expanded-{args.stage}"
        if model.exists():
            raise ValueError(f"Refusing to reuse or overwrite {model}; use a new DEMO_DIR for a retry.")
        expansion_seconds = execute([sys.executable, "-m", "ropa.expand", "--source", source,
                                      "--method", args.stage, "--target-head-dim", 128,
                                      "--output", model], work / f"{args.stage}-expansion.log")
        init = "pretrained"
        # CPU expansion can take time; recheck that the requested cards are still idle.
        choose_gpus(args.gpus)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc_per_node={len(devices)}", "-m", "ropa.train", "--model", model,
               "--init", init, "--tokenizer", work / "source-config", "--data", str(work / "data/c4-*.txt"),
               "--output", output, "--steps", args.steps, "--seq-length", args.seq_length,
               "--batch-size", 1, "--grad-accum", 1, "--warmup-steps", min(1, args.steps - 1),
               "--lr", "2e-5", "--seed", args.seed, "--precision", "bfloat16", "--distributed", "fsdp",
               "--attention", "sdpa", "--gradient-checkpointing", "--save-every", 0, "--log-every", 1]
    if args.stage == "zero_padding":
        print("NOTE: Pure Zero-Padding leaves added all-zero FFN units with zero gradients. "
              "This workflow accepts that limitation; it does not fix trainability.")
        command.append("--acknowledge-zero-padding")
    seconds = execute(command, work / f"{args.stage}-training.log")
    rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    if (len(rows) != args.steps or rows[-1]["step"] != args.steps
            or not all(math.isfinite(row["loss"]) for row in rows) or not complete_checkpoint(output / "final")):
        raise ValueError("Missing steps, non-finite loss, or incomplete final checkpoint; do not treat this run as successful.")
    write(work / f"{args.stage}-summary.json", dict(status="complete", stage=args.stage, gpus=devices,
          source_checkpoint=str(source) if init == "pretrained" else None,
          command=list(map(str, command)), steps=args.steps, input_tokens=input_tokens,
          expansion_seconds=expansion_seconds, training_command_seconds=seconds,
          train_dir=str(output), first_loss=rows[0]["loss"], last_loss=rows[-1]["loss"],
          timing_note="Command time includes load/final save; train.jsonl elapsed_seconds excludes them.",
          scope="Short real-model/data workflow test, not a converged model or efficacy comparison."))
    print(f"SUCCESS: {output / 'final'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "source", "zero_padding", "ropa", "target"])
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--source-checkpoint", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.documents < 1 or not 2 <= args.seq_length <= 2048:
        parser.error("Require positive steps/documents and sequence length between 2 and 2048.")
    args.work_dir = args.work_dir.expanduser().resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with (args.work_dir / ".demo.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another script is using this DEMO_DIR; run the stages sequentially.")
        (prepare if args.stage == "prepare" else train)(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"Stopped: {error}")
