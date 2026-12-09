"""Two-GPU FSDP training/save/reload smoke test; no downloads or large models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from transformers import AutoModelForCausalLM
from test_core import fixture


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two idle GPUs using CUDA_VISIBLE_DEVICES.")
    with tempfile.TemporaryDirectory(prefix="ropa-gpu-smoke-") as directory:
        root = Path(directory)
        source, data = fixture(root)
        target, training = root / "target", root / "training"
        run("-m", "ropa.expand", "--source", source, "--output", target,
            "--method", "ropa", "--target-head-dim", "16")
        run("-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
            "-m", "ropa.train", "--model", target, "--data", data, "--output", training,
            "--steps", "2", "--warmup-steps", "0", "--seq-length", "8",
            "--batch-size", "1", "--grad-accum", "2", "--precision", "bfloat16",
            "--distributed", "fsdp", "--gradient-checkpointing", "--save-every", "1")
        model = AutoModelForCausalLM.from_pretrained(training / "final")
        assert torch.isfinite(model(torch.tensor([[1, 4, 8]])).logits).all()
        assert (training / "checkpoint-1/config.json").exists()
        run("-m", "ropa.evaluate", "--source", source, "--target", target, "--data", data,
            "--output", root / "evaluation", "--seq-length", "8", "--sequences", "2",
            "--device", "cuda:0")
        summary = json.loads((root / "evaluation/summary.json").read_text())
        assert summary["mean_tv"] < 1e-5, summary
        print("PASS: two-GPU FSDP BF16 accumulation/checkpoint/save/reload and FP32 CUDA diagnostics")


if __name__ == "__main__":
    main()

