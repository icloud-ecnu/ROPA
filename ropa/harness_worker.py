"""One checkpoint per process; writes unrounded results and paired sample scores."""
import argparse
import gzip
import json
from pathlib import Path
import time
from .experiment_utils import read, write
from .harness_experiments import METRICS, compact_samples, metric_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request",type=Path,required=True)
    args = ap.parse_args()
    request = read(args.request)
    p, output = request["protocol"], Path(request["output"])
    import torch
    import datasets
    from lm_eval import simple_evaluate
    from lm_eval.utils import handle_non_serializable
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Worker requires exactly one visible BF16-capable GPU.")
    # Explicit opt-in only, even if a task YAML or inherited environment enables it.
    original = datasets.load_dataset
    def load(*a,**kw):
        kw["trust_remote_code"] = p["allow_dataset_code"]
        return original(*a,**kw)
    datasets.load_dataset = load
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    result = simple_evaluate(model="hf",model_args=dict(pretrained=request["checkpoint"],
        dtype=p["dtype"],attn_implementation=p["attention"],max_length=p["max_length"],
        trust_remote_code=False),tasks=list(METRICS),num_fewshot=0,batch_size=p["batch_size"],
        device="cuda:0",limit=p["smoke_limit"] or None,bootstrap_iters=p["bootstrap_iters"],
        log_samples=True,apply_chat_template=False,fewshot_as_multiturn=False,random_seed=p["seeds"][0],
        numpy_random_seed=p["seeds"][1],torch_random_seed=p["seeds"][2],fewshot_random_seed=p["seeds"][3])
    if result is None:
        raise ValueError("Harness returned no result.")
    samples = result.pop("samples")
    # Convert numpy types/callables using Harness' own serializer, then validate.
    result = json.loads(json.dumps(result,default=handle_non_serializable))
    rows = metric_rows(result,smoke=bool(p["smoke_limit"]))
    paired, fingerprints = compact_samples(samples,rows)
    raw = output/"samples"
    raw.mkdir()
    for task, records in samples.items():
        with gzip.open(raw/f"{task}.jsonl.gz","wt",encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record,default=handle_non_serializable)+"\n")
    with gzip.open(output/"paired-samples.json.gz","wt",encoding="utf-8") as f:
        json.dump(paired,f)
    write(output/"results.json",result)
    write(output/"worker-summary.json",dict(fingerprints=fingerprints,rows=rows,
        wall_seconds=time.monotonic()-started,max_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        max_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        note="Task sampling standard errors are not training-seed variability or evidence of equivalence."))
    print(json.dumps(rows,indent=2),flush=True)


if __name__ == "__main__":
    main()
