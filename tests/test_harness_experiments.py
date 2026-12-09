"""Fabricated fixtures test reporting only; never used as experiment results."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from ropa.experiment_utils import ROOT, identity, plan, protected_exports, read, sha256, write
from ropa.harness_experiments import (METRICS, collect, compact_samples, jobs_for,
                                      metric_rows, stable_config, summarize)


def fixture(score=0.5):
    result = dict(results={},versions={},configs={},**{"n-shot":{},"n-samples":{}})
    samples = {}
    for task, metric in METRICS.items():
        result["results"][task] = {f"{metric},none":score,f"{metric}_stderr,none":0.1}
        result["versions"][task] = 1
        result["configs"][task] = {"task":task,"num_fewshot":0}
        result["n-shot"][task] = 0
        result["n-samples"][task] = dict(original=2,effective=2)
        values = [0,1] if score == .5 else [1,1]
        samples[task] = [dict(doc_id=i,doc_hash=f"doc{i}",prompt_hash=f"prompt{i}",
                             target_hash=f"target{i}",filter="none",**{metric:v}) for i,v in enumerate(values)]
    return result, samples


class HarnessProtocolTests(unittest.TestCase):
    def test_matched_budget_and_checkpoint_retention(self):
        p = plan(ROOT/"configs/llama11b.json")
        jobs = jobs_for(p)
        self.assertEqual(len(jobs),7)
        self.assertEqual([j["step"] for j in jobs if j["stage"] == "target"],[26000,30000])
        self.assertTrue({26000,30000} <= protected_exports(p,"target"))
        self.assertEqual(protected_exports(p,"source"),set())

    def test_metrics_counts_and_sample_fingerprints(self):
        result, samples = fixture()
        rows = metric_rows(result)
        _, fp = compact_samples(samples,rows)
        result2, samples2 = fixture(1.)
        _, fp2 = compact_samples(samples2,metric_rows(result2))
        self.assertEqual(fp,fp2)  # Accuracy changes must not change document identity.
        samples2["winogrande"][0]["prompt_hash"] = "changed"
        _, fp3 = compact_samples(samples2,metric_rows(result2))
        self.assertNotEqual(fp,fp3)
        result["n-samples"]["sciq"]["effective"] = 1
        with self.assertRaises(ValueError):
            metric_rows(result)
        result, _ = fixture()
        del result["results"]["arc_easy"]["acc_norm,none"]
        result["results"]["arc_easy"]["acc,none"] = .5
        with self.assertRaises(KeyError):
            metric_rows(result)  # Never silently substitute a different metric.
        self.assertEqual(stable_config("<function x at 0xabc>"),stable_config("<function x at 0xdef>"))

    def test_complete_and_partial_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            p = plan(ROOT/"configs/llama11b.json")
            jobs = jobs_for(p)
            protocol = dict(smoke_limit=0,test_fixture=True)
            write(output/"protocol.json",protocol)
            write(output/"evaluation-plan.json",dict(jobs=jobs,training_plan=p))
            summarize(output)
            self.assertFalse((output/"tables/paper_main.tex").exists())
            for job in jobs:
                folder = output/job["id"]/"attempts/test"
                result, samples = fixture(1. if job["stage"] == "ropa" else .5)
                paired, fp = compact_samples(samples,metric_rows(result))
                write(folder/"results.json",result)
                with gzip.open(folder/"paired-samples.json.gz","wt") as f:
                    json.dump(paired,f)
                write(folder/"worker-summary.json",dict(fingerprints=fp))
                write(output/job["id"]/"complete.json",dict(attempt="test",smoke=False,
                    protocol_hash=identity(protocol),fingerprints=fp,
                    files={n:sha256(folder/n) for n in ("results.json","paired-samples.json.gz","worker-summary.json")}))
            summarize(output)
            self.assertTrue(read(output/"tables/status.json")["complete"])
            main = (output/"tables/paper_main.tex").read_text()
            self.assertIn("+50.00",main)
            for line in (output/"tables/paper_appendix.tex").read_text().splitlines():
                if " & " in line:
                    self.assertEqual(line.count(" & "),12)
            collect(output)
            self.assertEqual(len(list(output.glob("harness-results-*.tar.gz"))),1)
            (output/jobs[-1]["id"]/"complete.json").unlink()
            summarize(output)
            self.assertFalse((output/"tables/paper_main.tex").exists())
            protocol["smoke_limit"] = 2
            write(output/"protocol.json",protocol)
            with self.assertRaises(ValueError):
                summarize(output)


if __name__ == "__main__":
    unittest.main()
