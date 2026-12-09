"""Launch the four TinyLlama-to-11B runs; never silently install or start all runs."""
import argparse
from datetime import datetime, timezone
import csv
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from .experiment_utils import (ROOT, checkpoint_files, execute, global_batch, identity,
                               plan, read, sha256, stage_spec, write)


def code_record():
    files = sorted((ROOT / "ropa").glob("*.py"))
    hashes = {str(f.relative_to(ROOT)): sha256(f) for f in files}
    def git(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unavailable"
    return dict(files=hashes, code_hash=identity(hashes), git_commit=git("rev-parse", "HEAD"),
                tracked_diff=git("diff", "--", "ropa", "scripts/experiments", "configs"))


def versions():
    names = ("torch", "transformers", "accelerate", "numpy", "mpmath", "safetensors", "datasets")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def inspect_machine(indices, root, stage, p):
    selected = indices.split(",")
    if len(selected) != 4 or len(set(selected)) != 4 or any(not i.isdigit() for i in selected):
        raise ValueError("GPUS must be four distinct nvidia-smi indices, e.g. 0,1,2,3.")
    keys = ["index", "uuid", "name", "memory.used", "memory.total", "driver_version"]
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu="+",".join(keys),
                                   "--format=csv,noheader,nounits"], text=True)
    available = {row[0].strip(): dict(zip(keys, (v.strip() for v in row))) for row in csv.reader(raw.splitlines())}
    devices = []
    for i in selected:
        if i not in available:
            raise ValueError(f"Missing GPU {i}.")
        gpu = available[i]
        if "A100" not in gpu["name"] or float(gpu["memory.total"]) < 38000:
            raise ValueError(f"This protocol requires A100 >=40GB; GPU {i}: {gpu['name']}.")
        if float(gpu["memory.used"]) > 1024:
            raise ValueError(f"GPU {i} is busy ({gpu['memory.used']} MiB used). No other processes will be stopped.")
        devices.append(gpu)
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    ram = int(mem["MemAvailable"].split()[0])/2**20
    free = shutil.disk_usage(root).free/2**30
    # Host construction/load/export and new+old checkpoint overlap need substantial headroom.
    min_ram = 24 if stage == "source" else 112
    min_disk = 30 if stage == "source" else 180
    if ram < min_ram or free < min_disk:
        raise ValueError(f"Available RAM={ram:.1f} GiB, disk={free:.1f} GiB. "
                         f"This stage's conservative guard requires >= {min_ram} GiB RAM and {min_disk} GiB disk. "
                         "Do not bypass the guard without checking load/save peaks.")
    topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True)
    return dict(gpus=devices, available_ram_gib=ram, free_disk_gib=free,
                hostname=platform.node(), platform=platform.platform(), cpu_count=os.cpu_count(),
                topology=topology.stdout, packages=versions(), plan_hash=identity(p))


def validate_prepared(root, p):
    manifest = read(root / "data/manifest.json")
    if manifest["status"] != "complete" or manifest["plan_hash"] != identity(p):
        raise ValueError("Data/config mismatch. Prepare a fresh root with the final plan.")
    for split in ("train", "validation"):
        path = root / "data" / manifest[split]["file"]
        if not path.is_file() or path.stat().st_size != manifest[split]["bytes"] or sha256(path) != manifest[split]["sha256"]:
            raise ValueError(f"Prepared {split} tokens changed or are missing.")
    for name, digest in manifest["tokenizer_files"].items():
        if sha256(root / "source-config" / name) != digest:
            raise ValueError("Source config/tokenizer changed after preparation.")
    if sha256(root / "target-config/config.json") != manifest["target_config_sha256"]:
        raise ValueError("Target configuration changed after preparation.")
    return manifest


def expand_if_needed(root, stage, p, provenance):
    source_run = root / "source"
    summary_path = source_run / "summary.json"
    if not summary_path.exists() or read(summary_path)["status"] != "complete":
        raise ValueError("Finish all declared source-training steps first; a paused pilot is not the trained source.")
    source_info = read(source_run / "run.json")
    if source_info["plan"] != p or source_info["cpu_test"]:
        raise ValueError("Source run does not match this GPU experiment plan.")
    source = source_run / "final"
    files = checkpoint_files(source)
    source_hashes = {f.name: sha256(f) for f in files}
    target = root / "initializations" / stage
    marker = target / "construction-complete.json"
    expected = dict(source=str(source.resolve()), source_hashes=source_hashes,
                    method=stage, target_head_dim=p["target_head_dim"], length=p["ropa_length"],
                    alpha=p["ropa_alpha"], radius=p["ropa_radius"], code_hash=provenance["code_hash"])
    if target.exists():
        if not marker.exists() or read(marker)["construction"] != expected:
            raise ValueError(f"Incomplete or incompatible initialization: {target}. Do not overwrite it.")
        info = read(marker)
        for name, digest in info["model_hashes"].items():
            if sha256(target / name) != digest:
                raise ValueError("Initialization weights changed.")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "ropa.expand", "--source", source, "--method", stage,
               "--target-head-dim", p["target_head_dim"], "--length", p["ropa_length"],
               "--alpha", p["ropa_alpha"], "--radius", p["ropa_radius"], "--output", target]
    elapsed = execute(command, target.parent / f"{stage}-construction.log")
    actual = read(target / "config.json")
    scratch = read(root / "target-config/config.json")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "rope_theta", "rms_norm_eps", "vocab_size"):
        if actual.get(key) != scratch.get(key):
            raise ValueError(f"Target-scratch architecture differs at {key}.")
    write(marker, dict(construction=expected, construction_seconds=elapsed,
                       model_hashes={f.name:sha256(f) for f in checkpoint_files(target)}))
    return target


def launch(args, root, p):
    if args.stage in ("zero_padding", "ropa") and not args.acknowledge_padding:
        raise ValueError("Set ACKNOWLEDGE_PADDING=1. Both non-integer branches retain inactive added FFN units; "
                         "this run evaluates the existing padded construction, not a trainability repair.")
    provenance = code_record()
    machine = inspect_machine(args.gpus, root, args.stage, p)
    manifest = validate_prepared(root, p)
    run = root / args.stage
    run.mkdir(exist_ok=True)
    inputs = dict(plan=p, code_hash=provenance["code_hash"], packages=machine["packages"], data_hash=identity(manifest))
    if (run / "inputs.json").exists() and read(run / "inputs.json") != inputs:
        raise ValueError("Code/packages/data/plan changed for this run. Use a new experiment root, not an untracked resume.")
    if (run / "run.json").exists() and not args.resume:
        raise ValueError("Run already started. Set RESUME=auto to resume a completed checkpoint.")
    if (run / "summary.json").exists() and read(run / "summary.json")["status"] == "complete":
        raise ValueError("Run already completed; refusing to train again in this directory.")
    write(run / "inputs.json", inputs)
    resume = None
    if args.resume:
        resume = Path(read(run / "latest.json")["checkpoint"]) if args.resume == "auto" else Path(args.resume).resolve()
        if resume.parent != (run / "checkpoints").resolve() or not (resume / "complete.json").exists():
            raise ValueError("Resume must be a completed checkpoint belonging to this run.")
        if not read(resume / "complete.json").get("resumable", True):
            raise ValueError("This checkpoint only retains exported weights, not optimizer state.")
        if resume != Path(read(run / "latest.json")["checkpoint"]):
            raise ValueError("Resume only the latest checkpoint in this run; older branches require a new run directory.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(g["uuid"] for g in machine["gpus"])
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = root / f"{args.stage}-config" if args.stage in ("source", "target") else expand_if_needed(root, args.stage, p, provenance)
    # Expansion may take a while; do not steal cards that became occupied in the meantime.
    machine = inspect_machine(args.gpus, root, args.stage, p)
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    attempt_dir = run / "attempts" / attempt
    attempt_dir.mkdir(parents=True)
    write(attempt_dir / "hardware.json", machine)
    write(attempt_dir / "code.json", provenance)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               "--nproc_per_node=4", "-m", "ropa.formal_train", "--root", root,
               "--config", root / "experiment-plan.json", "--stage", args.stage,
               "--model", model, "--attempt", attempt, "--stop-after", args.stop_after]
    if resume:
        command += ["--resume", resume]
    if args.acknowledge_padding:
        command += ["--acknowledge-padding"]
    write(attempt_dir / "command.json", list(map(str, command)))
    telemetry_file = (attempt_dir / "gpu-telemetry.csv").open("w")
    telemetry = subprocess.Popen(["nvidia-smi", "--id="+args.gpus,
        "--query-gpu=timestamp,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
        "--format=csv", "--loop=10"], stdout=telemetry_file, stderr=subprocess.STDOUT)
    started = time.monotonic()
    status = "failed"
    try:
        execute(command, attempt_dir / "console.log")
        status = read(attempt_dir / "summary.json")["status"]
    finally:
        telemetry.terminate()
        telemetry.wait()
        telemetry_file.close()
        seconds = time.monotonic()-started
        write(attempt_dir / "command-timing.json", dict(status=status, wall_seconds=seconds,
              gpu_hours=4*seconds/3600, note="Four GPU allocation-hours for this invocation, including load, eval, save. "
                                          "Construction has separate timing. Failed/replayed work is retained."))


def collect(root):
    """Only lightweight text/JSON reports; never include tokens or model/optimizer weights."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / f"results-for-review-{stamp}.tar.gz"
    selected = [root / "experiment-plan.json", root / "download-versions.json", root / "data/manifest.json"]
    for stage in ("source", "zero_padding", "ropa", "target"):
        run = root / stage
        selected.extend(run / name for name in ("inputs.json", "run.json", "summary.json", "latest.json"))
        for folder in (run / "attempts").glob("*"):
            selected.extend(f for f in folder.iterdir() if f.suffix in (".json", ".jsonl", ".csv", ".log"))
        for folder in (run / "checkpoints").glob("step-*"):
            selected.append(folder / "complete.json")
        selected.extend(root / "initializations" / stage / name for name in ("expansion.json", "construction-complete.json"))
        selected.append(root / "initializations" / f"{stage}-construction.log")
    with tarfile.open(destination, "x:gz") as archive:
        for path in sorted(set(selected)):
            if path.is_file():
                archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
    print(f"Send this report archive, not the checkpoints: {destination}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["check", "prepare", "source", "zero_padding", "ropa", "target", "collect"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/llama11b.json")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--resume", default="")
    ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--acknowledge-padding", action="store_true")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        collect(root)
        return
    p = plan(args.config)
    saved = root / "experiment-plan.json"
    if saved.exists() and read(saved) != p:
        raise ValueError("Experiment plan changed. Use a new EXPERIMENT_ROOT; do not mix budgets or seeds.")
    write(saved, p)
    if args.stage == "check":
        print(json.dumps(inspect_machine(args.gpus, root, "target", p), indent=2))
        return
    if args.stage == "prepare":
        execute([sys.executable, "-m", "ropa.pretrain_data", "--root", root, "--config", saved], root / "prepare.log")
        return
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args, root, p)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        raise SystemExit(f"Stopped: {e}")
