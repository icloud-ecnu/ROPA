"""Offline tests: no network, model downloads, or GPUs."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from ropa.data import MAX_DOCUMENT_TOKENS, PackedText, document_tokens, resolve_files
from ropa.prepare_c4 import prepare_records


class DummyTokenizer:
    eos_token_id = 2

    def __call__(self, text, *, add_special_tokens, truncation, max_length):
        assert not add_special_tokens and truncation
        return {"input_ids": [len(word) + 3 for word in text.split()][:max_length]}


class C4PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "c4"

    def prepare(self, records, **kwargs):
        defaults = dict(budget_kind="documents", budget=2, shard_bytes=10)
        defaults.update(kwargs)
        return prepare_records(records, self.output, **defaults)

    def test_normalization_shards_and_manifest(self):
        result = self.prepare([{"text": " \n "}, {"text": "  one\ntwo\r\nthree "},
                               {"text": "四\u2028five"}, {"text": "not selected"}])
        files = resolve_files([str(self.output / "c4-*.txt")])
        self.assertEqual(len(files), 2)
        self.assertEqual("".join(Path(p).read_text() for p in files), "one two three\n四 five\n")
        self.assertEqual(result["bytes"], sum(Path(p).stat().st_size for p in files))
        self.assertEqual(result["skipped_empty"], 1)
        self.assertIsNone(result["tokens"])
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["status"], "complete")
        self.assertEqual(list(self.output.glob("*.partial")), [])
        import hashlib
        for path, shard in zip(files, result["shards"]):
            self.assertEqual(shard["sha256"], hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def test_byte_budget_counts_utf8_and_final_document(self):
        result = self.prepare([{"text": "你好"}] * 4, budget_kind="bytes", budget=8)
        self.assertEqual(result["documents"], 2)
        self.assertEqual(result["bytes"], 14)

    def test_token_budget_and_packed_text_match(self):
        tokenizer = DummyTokenizer()
        records = [{"text": "one two\nthree"}, {"text": "four five"}, {"text": "unread"}]
        result = self.prepare(records, budget_kind="tokens", budget=6, tokenizer=tokenizer)
        self.assertEqual(result["tokens"], 7)  # 3+EOS, 2+EOS; whole last document.
        files = resolve_files([str(self.output / "c4-*.txt")])
        expected = document_tokens("one two three", tokenizer) + document_tokens("four five", tokenizer)
        chunks = list(itertools.islice(PackedText(files, tokenizer, 3), 3))
        self.assertEqual(chunks[0].tolist() + chunks[1].tolist(), expected[:6])
        self.assertEqual(chunks[2].tolist(), expected[:3])  # corpus repeats; incomplete tail dropped

    def test_truncation_count_uses_training_rule(self):
        text = "a " * (MAX_DOCUMENT_TOKENS + 5)
        result = self.prepare([{"text": text}], budget_kind="tokens", budget=1,
                              tokenizer=DummyTokenizer())
        self.assertEqual(result["tokens"], MAX_DOCUMENT_TOKENS + 1)

    def test_existing_directory_is_not_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.prepare([])
        self.assertEqual(sentinel.read_text(), "keep")

    def test_insufficient_data_stays_partial(self):
        with self.assertRaisesRegex(ValueError, "Dataset ended"):
            self.prepare([{"text": "one doc"}])
        self.assertEqual(list(self.output.glob("*.txt")), [])
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "incomplete")
        self.assertEqual(manifest["documents"], 1)

    def test_interruption_is_not_a_complete_dataset(self):
        def interrupted():
            yield {"text": "first document"}
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.prepare(interrupted())
        self.assertEqual(list(self.output.glob("*.txt")), [])
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["status"], "incomplete")

    def test_tokenizer_required(self):
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            self.prepare([], budget_kind="tokens")
        self.assertFalse(self.output.exists())

    def test_bad_record_fails(self):
        with self.assertRaisesRegex(ValueError, "text"):
            self.prepare([{"text": None}])


if __name__ == "__main__":
    unittest.main()
