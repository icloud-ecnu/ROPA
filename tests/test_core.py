import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM,
                          AutoModelForCausalLM, PreTrainedTokenizerFast)
from ropa.solver import solve_local
from ropa.expand import initialize
from ropa.metrics import streamed_pair
from ropa.data import PackedText

torch.set_num_threads(1)


def toy(kind="llama"):
    config = dict(vocab_size=32, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=64, rope_theta=10000., attention_dropout=0.,
                  tie_word_embeddings=False, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(42)
    cls, model = (LlamaConfig, LlamaForCausalLM) if kind == "llama" else (Qwen2Config, Qwen2ForCausalLM)
    cfg = cls(**config)
    cfg._attn_implementation = "eager"
    return model(cfg).float().eval()


def fixture(root):
    source = root / "source"
    toy().save_pretrained(source)
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, **{f"w{i}": i + 3 for i in range(29)}}
    tk = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]",
                                       bos_token="[BOS]", eos_token="[EOS]")
    tokenizer.save_pretrained(source)
    data = root / "text.txt"
    data.write_text((" ".join(f"w{i % 29}" for i in range(128)) + "\n") * 4)
    return source, data


class SolverTests(unittest.TestCase):
    def test_exhaustive_small(self):
        fs, ft, length, base, alpha, radius = 3, 4, 8, 10000., .001, 2.
        result = solve_local(fs, ft, base, length, alpha, radius)
        delta = np.arange(length)
        a = np.sqrt(length - delta)[:, None] * np.exp(-1j * delta[:, None] * base ** (-np.arange(ft) / ft))
        b = math.sqrt(ft / fs) * np.sqrt(length - delta)[:, None] * np.exp(-1j * delta[:, None] * base ** (-np.arange(fs) / fs))
        lam, best = alpha * length * (length + 1) / 2, float("inf")
        for owner in itertools.product(range(fs), repeat=ft):
            if set(owner) != set(range(fs)) or any(abs(j * fs / ft - i) > radius for j, i in enumerate(owner)):
                continue
            value = 0.
            for i in range(fs):
                design = a[:, [j for j, k in enumerate(owner) if k == i]]
                c = np.linalg.solve(design.conj().T @ design + lam * np.eye(design.shape[1]), design.conj().T @ b[:, i])
                value += np.linalg.norm(design @ c - b[:, i]) ** 2 + lam * np.linalg.norm(c) ** 2
            best = min(best, value)
        self.assertAlmostEqual(result["objective"], best, places=10)

    def test_integer_exact_and_infeasible(self):
        result = solve_local(4, 8, 10000., alpha=0, radius=1)
        self.assertEqual(result["raw_residual"], 0.)
        self.assertEqual(sorted(sum(result["groups"], [])), list(range(8)))
        with self.assertRaises(ValueError):
            solve_local(4, 6, 10000., radius=0)


class ConstructionTests(unittest.TestCase):
    def test_integer_gqa_roundtrip_and_streaming(self):
        ids = torch.tensor([[1, 5, 8, 9, 2, 6, 7, 4]])
        for kind in ("llama", "qwen2"):
            with self.subTest(model=kind):
                source = toy(kind)
                target, info = initialize(source, "ropa", 16)
                with torch.no_grad():
                    src = source(ids, output_attentions=True)
                    tgt = target(ids, output_attentions=True)
                torch.testing.assert_close(src.logits, tgt.logits, atol=2e-6, rtol=2e-5)
                for a, b in zip(src.attentions, tgt.attentions):
                    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
                rows, heads, logits = streamed_pair(source, target, ids, torch.device("cpu"), mode="clone")
                torch.testing.assert_close(logits[1], tgt.logits, atol=2e-6, rtol=2e-5)
                self.assertLess(max(r["tv"] for r in heads), 1e-5)
                with tempfile.TemporaryDirectory() as directory:
                    target.save_pretrained(directory)
                    loaded = AutoModelForCausalLM.from_pretrained(directory, attn_implementation="eager").eval()
                    with torch.no_grad():
                        torch.testing.assert_close(loaded(ids).logits, tgt.logits, atol=2e-6, rtol=2e-5)

    def test_padded_methods_share_non_qk_and_inactive_ffn(self):
        source = toy()
        ropa, info = initialize(source, "ropa", 12)
        baseline, _ = initialize(source, "zero_padding", 12)
        for name, param in ropa.named_parameters():
            if "q_proj" not in name and "k_proj" not in name:
                torch.testing.assert_close(param, dict(baseline.named_parameters())[name])
        for target in (ropa, baseline):
            target.train()
            ids = torch.tensor([[1, 4, 6, 7, 9, 2, 5, 8]])
            target(ids, labels=ids).loss.backward()
            for layer in target.model.layers:
                self.assertEqual(torch.count_nonzero(layer.mlp.gate_proj.weight.grad[64:]).item(), 0)
                self.assertEqual(torch.count_nonzero(layer.mlp.up_proj.weight.grad[64:]).item(), 0)
                self.assertEqual(torch.count_nonzero(layer.mlp.down_proj.weight.grad[:, 64:]).item(), 0)
        self.assertEqual(info["expansion_mode"], "pad")

    def test_input_guards(self):
        source = toy()
        with self.assertRaises(ValueError):
            initialize(source, "cloning", 12)
        with self.assertRaises(ValueError):
            initialize(source, "ropa", 16, max_band_width=1)
        source.config.rope_scaling = {"type": "linear", "factor": 2}
        with self.assertRaises(ValueError):
            initialize(source, "ropa", 16)

    def test_noninteger_qwen_streaming_matches_full_forward(self):
        source = toy("qwen2")
        target, info = initialize(source, "ropa", 12)
        ids = torch.tensor([[1, 5, 8, 9, 2, 6, 7, 4]])
        with torch.no_grad():
            expected = target(ids).logits
        _, _, logits = streamed_pair(source, target, ids, torch.device("cpu"), mode="pad")
        torch.testing.assert_close(logits[1], expected, atol=2e-6, rtol=2e-5)
        with tempfile.TemporaryDirectory() as directory:
            target.save_pretrained(directory)
            loaded = AutoModelForCausalLM.from_pretrained(directory, attn_implementation="eager").eval()
            with torch.no_grad():
                torch.testing.assert_close(loaded(ids).logits, expected, atol=2e-6, rtol=2e-5)


class EndToEndTests(unittest.TestCase):
    def test_export_train_reload_and_evaluate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, data = fixture(root)
            target, output, evaluation = root / "target", root / "train", root / "evaluation"
            def run(*args):
                result = subprocess.run([sys.executable, "-m", *map(str, args)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run("ropa.expand", "--source", source, "--output", target, "--method", "ropa", "--target-head-dim", "16")
            run("ropa.train", "--model", target, "--data", data, "--output", output,
                "--steps", "2", "--warmup-steps", "0", "--seq-length", "8",
                "--batch-size", "1", "--device", "cpu", "--precision", "float32", "--save-every", "1")
            self.assertTrue((output / "checkpoint-1/config.json").exists())
            loaded = AutoModelForCausalLM.from_pretrained(output / "final")
            self.assertTrue(torch.isfinite(loaded(torch.tensor([[1, 4, 8]])).logits).all())
            run("ropa.evaluate", "--source", source, "--target", target, "--data", data,
                "--output", evaluation, "--seq-length", "8", "--sequences", "2", "--device", "cpu")
            self.assertLess(json.loads((evaluation / "summary.json").read_text())["mean_tv"], 1e-5)

    def test_empty_data_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, data = fixture(root)
            data.write_text("")
            from transformers import AutoTokenizer
            with self.assertRaises(ValueError):
                next(iter(PackedText([str(data)], AutoTokenizer.from_pretrained(source), 8)))


if __name__ == "__main__":
    unittest.main()
