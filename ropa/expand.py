"""Export a static expanded Hugging Face model using the local subset DP."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .construction import build_target
from .solver import solve_local


def validate_source(source):
    cfg = source.config
    if cfg.model_type not in ("llama", "qwen2"):
        raise ValueError("Only standard Llama and Qwen2 architectures are supported.")
    if getattr(cfg, "rope_scaling", None) or getattr(cfg, "use_sliding_window", False):
        raise ValueError("Scaled RoPE and sliding-window attention are not validated.")
    ds = cfg.hidden_size // cfg.num_attention_heads
    if cfg.hidden_size % cfg.num_attention_heads or ds % 2:
        raise ValueError("Require uniform even Q/K head dimensions.")
    if getattr(cfg, "head_dim", ds) != ds:
        raise ValueError("Independent head_dim != hidden_size / num_heads is not supported.")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in source.parameters()):
        raise ValueError("Construct weights from a CPU FP32 source model.")
    return ds


def initialize(source, method, target_head_dim, length=8, alpha=None, radius=None,
               max_band_width=16):
    ds = validate_source(source)
    if target_head_dim <= ds or target_head_dim % 2:
        raise ValueError("Target head dimension must be even and larger than source.")
    integer = target_head_dim == 2 * ds
    if method == "cloning" and not integer:
        raise ValueError("Cloning currently supports only 2x head-dimension expansion.")
    # ROPA's tested non-Q/K rule is cloning at 2x, padding otherwise.
    mode = "clone" if method == "cloning" or (method == "ropa" and integer) else "pad"
    alpha = (0.0 if integer else 1e-3) if alpha is None else alpha
    radius = (1.0 if integer else 2.0) if radius is None else radius
    solution = None
    if method == "ropa":
        fs, ft = ds // 2, target_head_dim // 2
        width = max(sum(abs(j * fs - i * ft) <= radius * ft + 1e-10
                        for j in range(ft)) for i in range(fs))
        if width > max_band_width:
            raise ValueError(f"Candidate width {width} exceeds safety limit {max_band_width}. "
                             "DP has exponential width dependence; increase --max-band-width explicitly.")
        solution = solve_local(fs, ft, float(source.config.rope_theta), length, alpha, radius)
    internal = ("ropa_integer" if mode == "clone" else "ropa_noninteger") if method == "ropa" else method
    target, mode = build_target(source, internal, solution, target_head_dim)
    metadata = dict(method=method, implementation="local_subset_dp" if solution else "direct_expansion",
                    source_head_dim=ds, target_head_dim=target_head_dim, expansion_mode=mode,
                    source_parameters=sum(p.numel() for p in source.parameters()),
                    target_parameters=sum(p.numel() for p in target.parameters()),
                    solution=solution,
                    trainability_warning=("All-zero added FFN units have zero gradients. "
                                          "See docs/KNOWN_ISSUES.md.") if mode == "pad" else None)
    target.config.ropa_expansion = {k: v for k, v in metadata.items() if k != "solution"}
    return target, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="HF model ID or local checkpoint")
    parser.add_argument("--tokenizer", help="Defaults to source")
    parser.add_argument("--output", required=True, help="New output directory (must not exist)")
    parser.add_argument("--method", choices=["ropa", "cloning", "zero_padding"], required=True)
    parser.add_argument("--target-head-dim", type=int, required=True)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--max-band-width", type=int, default=16)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    source = AutoModelForCausalLM.from_pretrained(
        args.source, torch_dtype=torch.float32, attn_implementation="eager").cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.source)
    target, metadata = initialize(source, args.method, args.target_head_dim,
                                  args.length, args.alpha, args.radius, args.max_band_width)
    metadata["source"] = args.source
    output.mkdir(parents=True)
    target.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    (output / "expansion.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "solution"}, indent=2))


if __name__ == "__main__":
    main()

