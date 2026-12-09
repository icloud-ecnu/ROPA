"""Streaming, deterministic plain-text packing, with disjoint rank/worker chunks."""
import glob
import torch
from torch.utils.data import IterableDataset, get_worker_info

MAX_DOCUMENT_TOKENS = 65536


def document_tokens(text, tokenizer, max_document_tokens=MAX_DOCUMENT_TOKENS):
    """The shared preparation/training tokenization rule, including document EOS."""
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define EOS.")
    return tokenizer(text.strip(), add_special_tokens=False, truncation=True,
                     max_length=max_document_tokens)["input_ids"] + [tokenizer.eos_token_id]


def resolve_files(patterns):
    paths = sorted(set(p for pattern in patterns for p in glob.glob(pattern)))
    if not paths:
        raise ValueError("No data files matched.")
    return paths


class PackedText(IterableDataset):
    """Treat each nonempty UTF-8 line as one document and append EOS.

    Repeat files in sorted order. Chunk IDs are sharded across ranks/workers.
    A document is truncated to max_document_tokens to bound memory. An incomplete
    final chunk is dropped at every corpus pass. Fail instead of looping forever
    when a shard has no complete chunks.
    """
    def __init__(self, paths, tokenizer, length, rank=0, world_size=1,
                 max_document_tokens=MAX_DOCUMENT_TOKENS):
        if length < 2 or not 0 <= rank < world_size:
            raise ValueError("Invalid sequence length or rank.")
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define EOS.")
        self.paths, self.tokenizer, self.length = paths, tokenizer, length
        self.rank, self.world_size = rank, world_size
        self.max_document_tokens = max_document_tokens

    def __iter__(self):
        worker = get_worker_info()
        workers, worker_id = (worker.num_workers, worker.id) if worker else (1, 0)
        shard, total = self.rank * workers + worker_id, self.world_size * workers
        while True:
            pending, chunk, yielded = [], 0, False
            for path in self.paths:
                with open(path, encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        pending.extend(document_tokens(line, self.tokenizer, self.max_document_tokens))
                        offset = 0
                        while len(pending) - offset >= self.length:
                            if chunk % total == shard:
                                yielded = True
                                yield torch.tensor(pending[offset:offset + self.length], dtype=torch.long)
                            chunk += 1
                            offset += self.length
                        pending = pending[offset:]
            if not yielded:
                raise ValueError("This data shard has no full sequences. Supply more text or reduce sequence length/world size.")
