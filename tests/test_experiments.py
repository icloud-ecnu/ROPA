"""Offline CPU tests only; these do not qualify the four-A100/11B run."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tarfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from test_core import fixture
from ropa.experiment_utils import ROOT, global_batch, parameter_count, plan, read, stage_spec, write
from ropa.formal_train import cleanup_checkpoints, lr_multiplier, sequence_indices
from ropa.experiment import collect
from ropa.pretrain_data import pack_records


class ExperimentUnitTests(unittest.TestCase):
    def test_parameter_counts(self):
        cfg = SimpleNamespace(hidden_size=2048, intermediate_size=5632, num_hidden_layers=22,
                              num_attention_heads=32, num_key_value_heads=4, vocab_size=32000)
        self.assertEqual(parameter_count(cfg), 1100048384)
        cfg.hidden_size, cfg.intermediate_size = 6784, 18656
        self.assertEqual(parameter_count(cfg), 11065714816)

    def test_budgets_and_pairing(self):
        p = plan(ROOT / "configs/llama11b.json")
        self.assertEqual(global_batch(p), 32)
        self.assertEqual(p["target_scratch_steps"]*global_batch(p)*p["sequence_length"], 983040000)
        a, b = stage_spec(p, "zero_padding"), stage_spec(p, "ropa")
        self.assertEqual(a, b)
        self.assertEqual(a["offset_sequences"], 640000)
        indices = [i for micro in range(8) for rank in range(4)
                   for i in sequence_indices(2, micro, rank, 4, 1, 8, a["offset_sequences"])]
        self.assertEqual(indices, list(range(640032, 640064)))
        self.assertEqual(lr_multiplier(0, 100, 2, .1), 0)
        self.assertEqual(lr_multiplier(2, 100, 2, .1), 1)
        self.assertAlmostEqual(lr_multiplier(100, 100, 2, .1), .1)

    def test_packing(self):
        class Tokenizer:
            eos_token_id = 2
            def __call__(self, texts, **kwargs):
                return {"input_ids": [[int(x) for x in t.split()] for t in texts]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"train.bin"
            info = pack_records([{"text":"3\n4"}, {"text":"5 6 7"}], Tokenizer(), path, 5)
            self.assertEqual(np.fromfile(path, dtype="<u4").tolist(), [3,4,2,5,6])
            self.assertEqual(info["bytes"], 20)
            with self.assertRaises(FileExistsError):
                pack_records([], Tokenizer(), path, 5)
            with self.assertRaises(ValueError):
                pack_records([], Tokenizer(), Path(tmp)/"empty.bin", 5)

    def test_bf16_adam_moments(self):
        p = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        opt = torch.optim.AdamW([p], foreach=False)
        p.sum().backward()
        opt.step()
        self.assertEqual(opt.state[p]["exp_avg"].dtype, torch.bfloat16)
        self.assertEqual(opt.state[p]["exp_avg_sq"].dtype, torch.bfloat16)

    def test_retention_and_report_excludes_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"ropa/checkpoints"
            for step in (1,2,3):
                d = folder/f"step-{step:08d}"
                write(d/"complete.json",dict(step=step,world_size=1,resumable=True))
                (d/"state-rank0.pt").write_bytes(b"test-state")
                (d/"model").mkdir()
                (d/"model/model.safetensors").write_bytes(b"test-weights")
            cleanup_checkpoints(folder,1,{2})
            self.assertFalse((folder/"step-00000001").exists())
            self.assertFalse((folder/"step-00000002/state-rank0.pt").exists())
            self.assertFalse(read(folder/"step-00000002/complete.json")["resumable"])
            self.assertTrue((folder/"step-00000002/model/model.safetensors").exists())
            self.assertTrue((folder/"step-00000003/state-rank0.pt").exists())
            write(root/"experiment-plan.json",dict(test_only=True))
            collect(root)
            with tarfile.open(next(root.glob("results-for-review-*.tar.gz"))) as bundle:
                self.assertIn("experiment-plan.json",bundle.getnames())
                self.assertTrue(all(name.endswith(".json") for name in bundle.getnames()))


class ExperimentResumeTests(unittest.TestCase):
    def test_continuous_matches_resumed_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            assets = parent/"assets"
            assets.mkdir()
            source, _ = fixture(assets)
            p = read(ROOT/"configs/llama11b.json")
            p.update(source_steps=3, continuation_steps=2, target_scratch_steps=5,
                     sequence_length=8, micro_batch_size=1, gradient_accumulation=2,
                     validation_sequences=4, eval_every=1, save_every=1, export_steps=[2,3])
            config = parent/"plan.json"
            write(config,p)
            def setup(name):
                root = parent/name
                shutil.copytree(source, root/"source-config")
                (root/"data").mkdir()
                ids = (np.arange(320)%29+3).astype("<u4")
                ids.tofile(root/"data/train.bin")
                ids[:32].tofile(root/"data/validation.bin")
                write(root/"data/manifest.json", dict(status="complete", test_only=True))
                return root
            def run(root, attempt, *args):
                command = [sys.executable,"-m","ropa.formal_train","--root",str(root),
                           "--config",str(config),"--stage","source","--model",str(root/"source-config"),
                           "--attempt",attempt,"--cpu-test",*map(str,args)]
                result = subprocess.run(command, cwd=ROOT, capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            full, resumed = setup("full"), setup("resumed")
            run(full,"full")
            run(resumed,"pilot","--stop-after",1)
            ckpt = read(resumed/"source/latest.json")["checkpoint"]
            run(resumed,"resume","--resume",ckpt)
            a = AutoModelForCausalLM.from_pretrained(full/"source/final").state_dict()
            b = AutoModelForCausalLM.from_pretrained(resumed/"source/final").state_dict()
            for name in a:
                torch.testing.assert_close(a[name],b[name],rtol=0,atol=0)
            losses = lambda f: [json.loads(line)["loss"] for line in f.read_text().splitlines()]
            self.assertEqual(losses(full/"source/attempts/full/train.jsonl"),
                             losses(resumed/"source/attempts/pilot/train.jsonl")+
                             losses(resumed/"source/attempts/resume/train.jsonl"))
            self.assertFalse(Path(ckpt).exists())
            self.assertEqual(read(resumed/"source/summary.json")["status"],"complete")
            # Final weights existed, but metadata/finalization could have been interrupted.
            final_ckpt = read(resumed/"source/latest.json")["checkpoint"]
            run(resumed,"finalize","--resume",final_ckpt)
            self.assertEqual(read(resumed/"source/summary.json")["step"],3)


if __name__ == "__main__":
    unittest.main()
