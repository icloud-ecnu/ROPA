"""Stream C4 into the line-oriented text format consumed by PackedText.

No model weights or GPUs are needed. Output directories must be new. Downloads
are deliberately not resumed by byte offset: that can silently duplicate data.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from ropa.data import MAX_DOCUMENT_TOKENS, document_tokens


def positive_int(value):
    try:
        result = int(value)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("Use a positive integer, e.g. 150000000.")
    if result <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Value must be finite and positive.")
    return result


def prepare_records(records, output, *, budget_kind, budget, shard_bytes,
                    tokenizer=None, provenance=None, progress_every=10000):
    """Write complete documents until a budget is met; final document may overshoot.

    The injectable record iterator permits offline tests of the exact same path
    used for streamed C4. All shards remain *.partial until preparation succeeds.
    """
    if budget_kind not in {"documents", "bytes", "tokens"} or budget <= 0 or shard_bytes <= 0:
        raise ValueError("Invalid budget or shard size.")
    if budget_kind == "tokens" and tokenizer is None:
        raise ValueError("A tokenizer is required for a token budget.")
    if tokenizer is not None and tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define EOS.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(source=provenance or {}, status="incomplete",
                    budget_kind=budget_kind, requested_budget=budget,
                    documents=0, bytes=0, tokens=0 if tokenizer is not None else None,
                    skipped_empty=0, shards=[],
                    preprocessing="Join document lines with spaces; strip; append one newline.",
                    selection="Dataset order, no shuffle; stop after a complete document.",
                    token_count_includes_eos=True if tokenizer is not None else None,
                    max_document_tokens=MAX_DOCUMENT_TOKENS,
                    shard_target_bytes=shard_bytes)
    started = time.monotonic()
    handle = None
    digest = None
    current = None

    def save_manifest():
        manifest["elapsed_seconds"] = time.monotonic() - started
        temp = output / "manifest.json.partial"
        temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(output / "manifest.json")

    def close_shard():
        if handle is not None:
            handle.close()
            current["sha256"] = digest.hexdigest()

    save_manifest()
    try:
        for record in records:
            text = record.get("text")
            if not isinstance(text, str):
                raise ValueError("C4 record is missing a string 'text' field.")
            text = " ".join(text.splitlines()).strip()
            if not text:
                manifest["skipped_empty"] += 1
                continue
            encoded = (text + "\n").encode("utf-8")
            count = len(document_tokens(text, tokenizer)) if tokenizer is not None else None
            if handle is None or current["bytes"] >= shard_bytes:
                close_shard()
                name = f"c4-{len(manifest['shards']):05d}.txt"
                handle = (output / (name + ".partial")).open("xb")
                digest = hashlib.sha256()
                current = dict(file=name, documents=0, bytes=0)
                manifest["shards"].append(current)
            handle.write(encoded)
            digest.update(encoded)
            current["bytes"] += len(encoded)
            current["documents"] += 1
            manifest["documents"] += 1
            manifest["bytes"] += len(encoded)
            if count is not None:
                manifest["tokens"] += count
            if manifest["documents"] % progress_every == 0:
                print(f"documents={manifest['documents']:,}, "
                      f"GiB={manifest['bytes'] / 2**30:.3f}, tokens={manifest['tokens']}", flush=True)
                save_manifest()
            if manifest[budget_kind] >= budget:
                break
        if manifest[budget_kind] < budget:
            raise ValueError("Dataset ended before the requested budget was reached. "
                             "Use a smaller budget and a new output directory.")
        close_shard()
        handle = None
        for shard in manifest["shards"]:
            (output / (shard["file"] + ".partial")).rename(output / shard["file"])
        manifest["status"] = "complete"
        save_manifest()
    except BaseException as error:
        close_shard()
        manifest["status"] = "incomplete"
        manifest["error"] = f"{type(error).__name__}: {error}"
        save_manifest()
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New directory for text shards and manifest.")
    amount = parser.add_mutually_exclusive_group(required=True)
    amount.add_argument("--max-documents", type=positive_int, help="Number of nonempty documents.")
    amount.add_argument("--target-gib", type=positive_float, help="Uncompressed UTF-8 output GiB (not download bytes).")
    amount.add_argument("--target-tokens", type=positive_int, help="Token budget including EOS; requires --tokenizer.")
    parser.add_argument("--tokenizer", help="Training tokenizer directory or Hugging Face ID; no model weights loaded.")
    parser.add_argument("--tokenizer-revision", help="Tokenizer revision when using a Hugging Face ID.")
    parser.add_argument("--config", default="en", help="C4 configuration; default: en.")
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--revision", default="main", help="Dataset revision, resolved to a commit and recorded.")
    parser.add_argument("--shard-mib", type=positive_float, default=256, help="Output shard size, rounded up to a whole document.")
    parser.add_argument("--cache-dir", help="Optional Hugging Face datasets cache directory.")
    parser.add_argument("--progress-every", type=positive_int, default=10000)
    args = parser.parse_args()
    if args.target_tokens and not args.tokenizer:
        parser.error("--target-tokens requires --tokenizer (use the same tokenizer as training).")
    if Path(args.output).exists():
        parser.error("Output directory already exists. Choose a new directory; existing files are never overwritten.")
    try:
        from datasets import load_dataset
    except ImportError:
        parser.error("Install the data dependency first: python -m pip install -r requirements-data.txt")
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    revision = HfApi().dataset_info("allenai/c4", revision=args.revision).sha
    tokenizer = (AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
                 if args.tokenizer else None)
    if args.target_tokens:
        kind, budget = "tokens", args.target_tokens
    elif args.target_gib:
        kind, budget = "bytes", math.ceil(args.target_gib * 2**30)
    else:
        kind, budget = "documents", args.max_documents
    print(f"Streaming allenai/c4 ({args.config}/{args.split}) at {revision}. "
          f"Budget: {budget:,} {kind}. No GPU is used.", flush=True)
    records = load_dataset("allenai/c4", args.config, split=args.split,
                           revision=revision, streaming=True, cache_dir=args.cache_dir)
    result = prepare_records(records, args.output, budget_kind=kind, budget=budget,
                             shard_bytes=math.ceil(args.shard_mib * 2**20), tokenizer=tokenizer,
                             progress_every=args.progress_every,
                             provenance=dict(dataset="allenai/c4", config=args.config, split=args.split,
                                             revision=revision, tokenizer=args.tokenizer,
                                             tokenizer_revision=args.tokenizer_revision))
    print(f"Complete: {result['documents']:,} documents, {result['bytes']:,} bytes, "
          f"{result['tokens']} tokens. Manifest: {args.output}/manifest.json")
    print(f'Training input: --data "{args.output}/c4-*.txt"')


if __name__ == "__main__":
    main()
