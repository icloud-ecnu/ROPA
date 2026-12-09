"""Paired step-0 attention/hidden-state/loss diagnostics on identical packed tokens."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from .data import PackedText, resolve_files
from .expand import validate_source
from .metrics import streamed_pair, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--tokenizer", help="Defaults to source; use the same tokenizer for both models")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output", required=True, help="New directory")
    parser.add_argument("--seq-length", type=int, default=1024)
    parser.add_argument("--sequences", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    if args.sequences < 1:
        parser.error("--sequences must be positive")
    source = AutoModelForCausalLM.from_pretrained(args.source, torch_dtype=torch.float32,
                                                attn_implementation="eager").cpu().eval()
    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=torch.float32,
                                                attn_implementation="eager").cpu().eval()
    validate_source(source)
    validate_source(target)
    for attr in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size"):
        if getattr(source.config, attr) != getattr(target.config, attr):
            raise ValueError(f"Paired diagnostics require equal {attr}")
    metadata = getattr(target.config, "ropa_expansion", {})
    mode = metadata.get("expansion_mode")
    if mode not in ("pad", "clone"):
        raise ValueError("Missing expansion metadata. Export with python -m ropa.expand first.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.source)
    data = iter(PackedText(resolve_files(args.data), tokenizer, args.seq_length))
    modules, heads, losses, tokens = [], [], [], []
    for sequence in range(args.sequences):
        ids = next(data)[None]
        tokens.append(ids[0].tolist())
        rows, cells, logits = streamed_pair(source, target, ids, torch.device(args.device), mode=mode)
        for row in rows + cells:
            row["sequence"] = sequence
        modules.extend(rows)
        heads.extend(cells)
        sl, tl = [float(F.cross_entropy(x[:, :-1].reshape(-1, x.shape[-1]), ids[:, 1:].reshape(-1)))
                  for x in logits]
        losses.append(dict(sequence=sequence, source_loss=sl, target_loss=tl, loss_delta=tl - sl))
        print(f"Sequence {sequence + 1}/{args.sequences}: source loss={sl:.6f}, target loss={tl:.6f}", flush=True)
    summary = summarize(modules, heads, losses, source.config.num_hidden_layers)
    output.mkdir(parents=True)
    # Token IDs allow exact local reproduction; do not redistribute private corpus content.
    for name, value in (("summary", summary), ("modules", modules), ("heads", heads),
                        ("losses", losses), ("tokens", tokens), ("arguments", vars(args))):
        (output / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

