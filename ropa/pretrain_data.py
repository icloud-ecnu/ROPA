"""Prepare a version-pinned, finite C4 token stream; train and validation stay separate."""
import argparse
import copy
import fcntl
from pathlib import Path
import time
import numpy as np
from .experiment_utils import global_batch, identity, parameter_count, plan, read, sha256, write


def pack_records(records, tokenizer, path, token_budget, batch_documents=64):
    """Write little-endian uint32 token IDs, keeping exactly token_budget IDs.

    Same document normalization, truncation and EOS policy as ropa.data.
    The final document may be cut to meet the exact budget. No corpus repetition.
    """
    path = Path(path)
    if path.exists() or path.with_suffix(".partial").exists():
        raise FileExistsError(f"Refusing to overwrite {path}; use a fresh experiment root after incomplete preparation.")
    if token_budget < 1 or batch_documents < 1 or tokenizer.eos_token_id is None:
        raise ValueError("Positive budget and EOS token required.")
    temporary = path.with_suffix(".partial")
    count = docs = skipped = 0
    started = time.monotonic()
    iterator = iter(records)
    with temporary.open("xb") as output:
        while count < token_budget:
            texts = []
            for _ in range(batch_documents):
                record = next(iterator, None)
                if record is None:
                    break
                text = " ".join(record["text"].splitlines()).strip()
                if text:
                    texts.append(text)
                else:
                    skipped += 1
            if not texts:
                if record is None:
                    raise ValueError("Dataset exhausted before the requested token budget.")
                continue
            encoded = tokenizer(texts, add_special_tokens=False, truncation=True,
                                max_length=65536, return_attention_mask=False)["input_ids"]
            for ids in encoded:
                ids = ids + [tokenizer.eos_token_id]
                take = min(len(ids), token_budget - count)
                output.write(np.asarray(ids[:take], dtype="<u4").tobytes())
                count += take
                docs += 1
                if count == token_budget:
                    break
            if docs % 6400 < batch_documents or count == token_budget:
                print(f"{path.name}: {count:,}/{token_budget:,} tokens, {docs:,} documents", flush=True)
    temporary.replace(path)
    return dict(file=path.name, tokens=count, bytes=path.stat().st_size, sha256=sha256(path),
                documents_used=docs, empty_documents_skipped=skipped, seconds=time.monotonic()-started)


def prepare(root, config):
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    p = plan(config)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "data/manifest.json"
    if manifest.exists():
        info = read(manifest)
        if info["status"] != "complete" or info["plan_hash"] != identity(p):
            raise ValueError("Existing preparation has a different plan or is incomplete; use a new EXPERIMENT_ROOT.")
        for split in ("train", "validation"):
            f = root / "data" / info[split]["file"]
            if not f.exists() or sha256(f) != info[split]["sha256"]:
                raise ValueError(f"Missing/changed {split} token file.")
        print("Matching prepared data already exists. No redownload.")
        return
    request = root / "download-versions.json"
    versions = read(request) if request.exists() else dict(
        model_id=p["model_id"], model_revision=HfApi().model_info(p["model_id"]).sha,
        dataset="allenai/c4", dataset_revision=HfApi().dataset_info("allenai/c4").sha)
    if versions["model_id"] != p["model_id"]:
        raise ValueError("Model ID changed; use a new root.")
    write(request, versions)
    assets = root / "assets"
    snapshot_download(p["model_id"], revision=versions["model_revision"], local_dir=assets,
                      allow_patterns=["config.json", "tokenizer.json", "tokenizer.model",
                                      "tokenizer_config.json", "special_tokens_map.json"], max_workers=2)
    cfg = AutoConfig.from_pretrained(assets, local_files_only=True)
    if (cfg.model_type, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers,
            cfg.num_attention_heads, cfg.num_key_value_heads) != ("llama", 2048, 5632, 22, 32, 4):
        raise ValueError("Unexpected source architecture.")
    tk = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    cfg.save_pretrained(root / "source-config")
    tk.save_pretrained(root / "source-config")
    target = copy.deepcopy(cfg)
    ratio = p["target_head_dim"] / 64
    target.hidden_size = int(cfg.hidden_size * ratio)
    target.intermediate_size = int(cfg.intermediate_size * ratio)
    target.rms_norm_eps = cfg.rms_norm_eps / ratio  # Matches both existing padded constructions.
    target.tie_word_embeddings = False
    if hasattr(target, "head_dim"):
        target.head_dim = p["target_head_dim"]
    target.save_pretrained(root / "target-config")
    tk.save_pretrained(root / "target-config")
    data = root / "data"
    data.mkdir(exist_ok=True)
    info = dict(status="incomplete", plan=p, plan_hash=identity(p), versions=versions,
                source_parameters=parameter_count(cfg), target_parameters=parameter_count(target),
                tokenizer_files={f.name: sha256(f) for f in (root / "source-config").iterdir() if f.is_file()},
                target_config_sha256=sha256(root / "target-config/config.json"),
                encoding="little-endian uint32", document_max_tokens=65536, append_eos=True,
                selection="Seeded streaming-buffer shuffle, not a full-corpus uniform shuffle.",
                packing="Concatenated documents; exact token budget; final document may be truncated.")
    write(manifest, info)
    budgets = dict(train=p["target_scratch_steps"] * global_batch(p) * p["sequence_length"],
                   validation=p["validation_sequences"] * p["sequence_length"])
    for split, budget in budgets.items():
        records = load_dataset("allenai/c4", "en", split=split, revision=versions["dataset_revision"], streaming=True)
        records = records.shuffle(seed=p["data_seed"], buffer_size=p["shuffle_buffer"])
        info[split] = pack_records(records, tk, data / f"{split}.bin", budget)
        write(manifest, info)
    info["status"] = "complete"
    write(manifest, info)
    print(f"Prepared {budgets['train']:,} training tokens and {budgets['validation']:,} validation tokens.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(root, args.config)


if __name__ == "__main__":
    main()
