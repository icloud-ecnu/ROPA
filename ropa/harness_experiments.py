"""Sequential, restartable ten-task evaluation of the four-run 11B protocol."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import time
import uuid
from .experiment_utils import ROOT, checkpoint_files, execute, identity, plan, read, sha256, write

HARNESS_COMMIT = "f4d4b3de3ee6741a7151a9fe74945ee515262f4c"
# Same metric selection as the earlier ten-task research evaluation; no silent fallback.
METRICS = dict(arc_easy="acc_norm", arc_challenge="acc_norm", hellaswag="acc_norm",
               lambada_openai="acc", piqa="acc_norm", winogrande="acc", sciq="acc_norm",
               logiqa="acc_norm", logiqa2="acc_norm", openbookqa="acc_norm")
LABELS = ["ARC-E", "ARC-C", "HellaSwag", "LAMBADA", "PIQA", "WinoGrande",
          "SciQ", "LogiQA", "LogiQA2", "OBQA"]


def jobs_for(p):
    jobs = [dict(id="source_final", stage="source", step=p["source_steps"], continuation_step=None)]
    steps = sorted({s for s in p["export_steps"] if s <= p["continuation_steps"]}
                   | {p["continuation_steps"]})
    for s in steps:
        for stage in ("zero_padding", "ropa", "target"):
            actual = p["source_steps"]+s if stage == "target" else s
            jobs.append(dict(id=f"{stage}_{actual}", stage=stage, step=actual, continuation_step=s))
    return jobs


def metric_rows(result, smoke=False):
    if set(METRICS) != set(result["results"]):
        raise ValueError("Expected all ten tasks, without missing/substituted tasks.")
    rows = []
    for task, metric in METRICS.items():
        row = result["results"][task]
        score = float(row[f"{metric},none"])
        stderr = row.get(f"{metric}_stderr,none")
        stderr = None if stderr in (None, "N/A") else float(stderr)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid accuracy: {task}")
        if stderr is not None and (not math.isfinite(stderr) or stderr < 0):
            raise ValueError(f"Invalid standard error: {task}")
        n = result["n-samples"][task]
        if n["effective"] < 1 or (not smoke and n["effective"] != n["original"]):
            raise ValueError(f"Incomplete test split for {task}: {n}")
        if result["n-shot"][task] != 0:
            raise ValueError("Expected zero-shot results.")
        rows.append(dict(task=task, metric=metric, score_pct=score*100,
                         stderr_pp=None if stderr is None else stderr*100,
                         n=n["effective"]))
    return rows


def compact_samples(samples, rows):
    compact, fingerprints = {}, {}
    for row in rows:
        task, metric = row["task"], row["metric"]
        records = []
        for s in samples[task]:
            if s["filter"] != "none":
                raise ValueError("Unexpected sample filter.")
            records.append({**{k:s[k] for k in ("doc_id", "doc_hash", "prompt_hash", "target_hash")},
                            "value":float(s[metric])})
        records.sort(key=lambda x: str(x["doc_id"]))
        if len(records) != row["n"] or len({str(s["doc_id"]) for s in records}) != len(records):
            raise ValueError(f"Missing/duplicate samples: {task}")
        if any(s["value"] not in (0., 1.) for s in records):
            raise ValueError("Expected per-example accuracy indicators.")
        if abs(sum(s["value"] for s in records)/len(records)*100-row["score_pct"]) > 1e-8:
            raise ValueError("Sample scores disagree with the aggregate.")
        fingerprints[task] = identity([{k:v for k,v in s.items() if k != "value"} for s in records])
        compact[task] = records
    return compact, fingerprints


def backend_record():
    if sys.version_info[:2] != (3,10):
        raise ValueError("Use the separate Python 3.10 evaluation environment.")
    pins = dict(torch="2.6.0", transformers="4.44.2", accelerate="1.2.1", datasets="2.21.0", peft="0.15.2")
    for name, version in pins.items():
        if importlib.metadata.version(name).split("+")[0] != version:
            raise ValueError(f"Install requirements-eval.txt: expected {name}=={version}.")
    spec = importlib.util.find_spec("lm_eval")
    if spec is None:
        raise ValueError("Install the pinned Harness in requirements-eval.txt first.")
    direct = importlib.metadata.distribution("lm_eval").read_text("direct_url.json")
    commit = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    # Editable local checkout also supported, but require a clean pinned tree.
    if commit != HARNESS_COMMIT:
        checkout = Path(spec.origin).parent.parent
        rev = subprocess.run(["git","rev-parse","HEAD"],cwd=checkout,capture_output=True,text=True)
        dirty = subprocess.run(["git","status","--porcelain","--untracked-files=no"],
                               cwd=checkout,capture_output=True,text=True)
        if rev.stdout.strip() != HARNESS_COMMIT or dirty.returncode or dirty.stdout.strip():
            raise ValueError("Harness must be the unmodified commit pinned by requirements-eval.txt.")
    packages = sorted([d.metadata["Name"], d.version] for d in importlib.metadata.distributions() if d.metadata["Name"])
    return dict(harness_commit=HARNESS_COMMIT, packages=packages, python=sys.version,
                code_hash=identity({name:sha256(ROOT/"ropa"/name) for name in
                                   ("harness_experiments.py", "harness_worker.py", "experiment_utils.py")}))


def checkpoint_for(root, job):
    folder = root/job["stage"]/"checkpoints"/f"step-{job['step']:08d}"
    info = read(folder/"complete.json")
    run = read(root/job["stage"]/"run.json")
    if (run["cpu_test"] or info["step"] != job["step"] or info["signature"] != run["signature"]
            or run["plan"] != read(root/"experiment-plan.json")):
        raise ValueError(f"Invalid formal checkpoint: {folder}")
    model = folder/"model"
    files = checkpoint_files(model)
    files += [f for f in model.iterdir() if f.name in
              ("model.safetensors.index.json", "tokenizer.json", "tokenizer.model",
               "tokenizer_config.json", "special_tokens_map.json")]
    if not (model/"tokenizer_config.json").exists():
        raise ValueError("Missing checkpoint tokenizer.")
    return model, {f.name:sha256(f) for f in sorted(set(files))}


def read_completed(output, job):
    marker = read(output/job["id"]/"complete.json")
    folder = output/job["id"]/"attempts"/marker["attempt"]
    for name, digest in marker["files"].items():
        if sha256(folder/name) != digest:
            raise ValueError(f"Result changed after completion: {folder/name}")
    return marker, folder, metric_rows(read(folder/"results.json"), smoke=marker["smoke"])


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stable_config(value):
    """Ignore process-specific addresses in nested Harness callable reprs only."""
    if isinstance(value, dict):
        return {k:stable_config(v) for k,v in value.items()}
    if isinstance(value, list):
        return [stable_config(v) for v in value]
    if isinstance(value, str):
        return re.sub(r" at 0x[0-9a-fA-F]+>", " at <address>>", value)
    return value


def summarize(output):
    protocol = read(output/"protocol.json")
    if protocol["smoke_limit"]:
        raise ValueError("Smoke-test results cannot be used to produce paper tables.")
    jobs = read(output/"evaluation-plan.json")["jobs"]
    found, missing, long = {}, [], []
    reference = None
    for job in jobs:
        if not (output/job["id"]/"complete.json").exists():
            missing.append(job["id"])
            continue
        marker, folder, rows = read_completed(output, job)
        if marker["smoke"] or marker["protocol_hash"] != identity(protocol):
            raise ValueError("Protocol differs across results.")
        result = read(folder/"results.json")
        current = dict(samples=marker["fingerprints"], versions=result["versions"], configs=stable_config(result["configs"]))
        if reference is not None and current != reference:
            raise ValueError("Task definitions/test documents/prompts differ across models. Do not average them together.")
        reference = current
        mean = sum(row["score_pct"] for row in rows)/len(METRICS)
        found[job["id"]] = dict(job=job,rows=rows,mean=mean)
        for row in rows:
            long.append(dict(job=job["id"],stage=job["stage"],training_step=job["step"],**row))
    report = output/"tables"
    report.mkdir(exist_ok=True)
    write(report/"status.json",dict(complete=not missing,missing=missing,
          note="Single training seed. Task SE is not training-seed SD; no automatic equivalence/significance claim."))
    if long:
        write_csv(report/"task_scores.csv",long)
        write_csv(report/"macro_scores.csv",[dict(job=k,stage=v["job"]["stage"],
                  training_step=v["job"]["step"],macro_accuracy_pct=v["mean"]) for k,v in found.items()])
    if missing:
        for name in ("paper_main.tex","paper_appendix.tex","comparisons.csv"):
            (report/name).unlink(missing_ok=True)
        print("Partial results only; no paper tables. Missing: "+", ".join(missing))
        return
    comparisons = []
    for s in sorted({j["continuation_step"] for j in jobs if j["continuation_step"] is not None}):
        members = {j["stage"]:found[j["id"]] for j in jobs if j["continuation_step"] == s}
        base, ropa, scratch = (members[k] for k in ("zero_padding","ropa","target"))
        comparisons.append(dict(continuation_step=s,scratch_training_step=scratch["job"]["step"],
            target_scratch_pct=scratch["mean"],zero_padding_pct=base["mean"],ropa_pct=ropa["mean"],
            ropa_minus_zero_padding_pp=ropa["mean"]-base["mean"],
            ropa_minus_target_scratch_pp=ropa["mean"]-scratch["mean"]))
    write_csv(report/"comparisons.csv",comparisons)
    main = [r"\begin{table}[t]",r"\centering",r"\small",
            r"\caption{Ten-task macro accuracy (\%). Scratch uses the same total training-token budget. "
            r"$\Delta$ is ROPA minus Zero-Padding in percentage points, calculated before rounding.}",
            r"\label{tab:llama11b_harness}",r"\setlength{\tabcolsep}{3pt}",
            r"\renewcommand{\arraystretch}{1.2}",r"\begin{tabular}{lrrrr}",r"\toprule",
            r"Continuation & Scratch & Zero-Padding & \textit{ROPA} & $\Delta$ \\",r"\midrule"]
    for c in comparisons:
        main.append(f"{c['continuation_step']/1000:g}K & {c['target_scratch_pct']:.2f} & "
                    f"{c['zero_padding_pct']:.2f} & {c['ropa_pct']:.2f} & "
                    f"{c['ropa_minus_zero_padding_pp']:+.2f}"+r" \\")
    main += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    (report/"paper_main.tex").write_text("\n".join(main)+"\n")
    appendix = [r"\begin{table*}[t]",r"\centering",r"\small",
        r"\caption{Full ten-task accuracy (\%) for the approximately 11B experiment. "
        r"Step denotes each run's own optimizer step; source pretraining uses 20K steps.}",
        r"\label{tab:llama11b_harness_full}",r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll"+"r"*11+"}",r"\toprule",
        "Method & Step & Average & "+" & ".join(LABELS)+r" \\",r"\midrule"]
    names = dict(source="Source (1.1B)",zero_padding="Zero-Padding",ropa=r"\textit{ROPA}",target="Target-Scratch")
    for v in found.values():
        j = v["job"]
        appendix.append(f"{names[j['stage']]} & {j['step']/1000:g}K & {v['mean']:.2f} & "+
                        " & ".join(f"{r['score_pct']:.2f}" for r in v["rows"])+r" \\")
    appendix += [r"\bottomrule",r"\end{tabular}%",r"}",r"\end{table*}"]
    (report/"paper_appendix.tex").write_text("\n".join(appendix)+"\n")
    print(f"Verified full-suite tables: {report}")


def collect(output):
    summarize(output)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6]
    dest = output/f"harness-results-{stamp}.tar.gz"
    files = [output/"protocol.json", output/"evaluation-plan.json"]
    files.extend((output/"tables").glob("*"))
    for job in read(output/"evaluation-plan.json")["jobs"]:
        path = output/job["id"]
        files.append(path/"complete.json")
        for attempt in (path/"attempts").glob("*"):
            files.extend(attempt/name for name in ("request.json","results.json","paired-samples.json.gz",
                         "worker-summary.json","console.log","command-timing.json"))
    with tarfile.open(dest,"x:gz") as archive:
        for f in sorted(set(files)):
            if f.is_file():
                archive.add(f,arcname=str(f.relative_to(output)),recursive=False)
    print(f"Send this archive (no weights or raw sample logs): {dest}")


def run_jobs(args, root, output, p, jobs):
    backend = backend_record()
    protocol = dict(harness_commit=HARNESS_COMMIT,metrics=METRICS,num_fewshot=0,
        seeds=[0,1234,1234,1234],dtype="bfloat16",attention="sdpa",batch_size=args.batch_size,
        max_length=args.max_length,bootstrap_iters=1000,smoke_limit=args.smoke_limit,
        allow_dataset_code=args.allow_dataset_code,backend=backend)
    if (output/"protocol.json").exists() and read(output/"protocol.json") != protocol:
        raise ValueError("Evaluation settings/environment changed; use a new --output directory.")
    write(output/"protocol.json",protocol)
    chosen = set(args.jobs.split(",")) if args.jobs else {j["id"] for j in jobs}
    if not chosen <= {j["id"] for j in jobs}:
        raise ValueError("Unknown job ID; use 'plan' to see available IDs.")
    if not args.gpu.isdigit():
        raise ValueError("--gpu must be one physical nvidia-smi index.")
    for job in jobs:
        if job["id"] not in chosen:
            continue
        model, hashes = checkpoint_for(root,job)
        expected = identity(dict(protocol=protocol,job=job,model_hashes=hashes))
        marker_path = output/job["id"]/"complete.json"
        if marker_path.exists():
            marker, _, _ = read_completed(output,job)
            if marker["identity"] != expected:
                raise ValueError("Checkpoint or evaluation protocol changed; refusing stale-result reuse.")
            print(f"Already complete and verified: {job['id']}")
            continue
        raw = subprocess.check_output(["nvidia-smi","--id="+args.gpu,
              "--query-gpu=uuid,name,memory.used,memory.total","--format=csv,noheader,nounits"],text=True)
        gpu_uuid, name, used, total = [s.strip() for s in next(csv.reader(raw.splitlines()))]
        if "A100" not in name or float(total) < 38000 or float(used) > 1024:
            raise ValueError(f"Need an idle A100 >=40GB for evaluation; selected: {raw.strip()}")
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
        folder = output/job["id"]/"attempts"/attempt
        folder.mkdir(parents=True)
        write(folder/"request.json",dict(protocol=protocol,job=job,checkpoint=str(model),model_hashes=hashes,
              output=str(folder),identity=expected,hardware=dict(gpu=raw.strip(),host=platform.node())))
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["OMP_NUM_THREADS"] = "1"
        started, status = time.monotonic(), "failed"
        try:
            execute([sys.executable,"-m","ropa.harness_worker","--request",folder/"request.json"],folder/"console.log")
            result = read(folder/"results.json")
            metric_rows(result,smoke=bool(args.smoke_limit))
            worker = read(folder/"worker-summary.json")
            names = ("results.json","paired-samples.json.gz","worker-summary.json")
            write(marker_path,dict(identity=expected,protocol_hash=identity(protocol),attempt=attempt,
                  smoke=bool(args.smoke_limit),fingerprints=worker["fingerprints"],
                  files={n:sha256(folder/n) for n in names}))
            status = "complete"
        finally:
            write(folder/"command-timing.json",dict(status=status,wall_seconds=time.monotonic()-started,
                  scope="One-GPU evaluation command, including model/data loading; separate from training cost."))
    if not args.smoke_limit:
        summarize(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["plan","run","summarize","collect"])
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--jobs",default="",help="Comma-separated IDs from plan; default all seven.")
    ap.add_argument("--gpu",default="0")
    ap.add_argument("--batch-size",type=int,default=1)
    ap.add_argument("--max-length",type=int,default=2048)
    ap.add_argument("--smoke-limit",type=int,default=0,help="Testing only; automatically uses a separate output folder.")
    ap.add_argument("--allow-dataset-code",action="store_true")
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    p = plan(root/"experiment-plan.json")
    jobs = jobs_for(p)
    if args.action == "plan":
        for job in jobs:
            f = root/job["stage"]/"checkpoints"/f"step-{job['step']:08d}"/"model"
            print(f"{job['id']:25} {'FOUND' if (f/'config.json').exists() else 'MISSING'}  {f}")
        return
    if args.batch_size < 1 or args.smoke_limit < 0 or not 2 <= args.max_length <= 2048:
        raise ValueError("Require batch>=1, smoke-limit>=0, and max-length in [2,2048].")
    output = (args.output or root/("harness11b-smoke" if args.smoke_limit else "harness11b")).expanduser().resolve()
    if args.action != "run":
        (summarize if args.action == "summarize" else collect)(output)
        return
    for key in ("RANK","LOCAL_RANK","WORLD_SIZE"):
        if key in os.environ:
            raise ValueError("Launch this script directly, not via torchrun/accelerate.")
    # Prevent evaluating a checkpoint while training may replace/retire it.
    with (root/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output.mkdir(parents=True,exist_ok=True)
        ep = dict(training_plan=p,jobs=jobs)
        if (output/"evaluation-plan.json").exists() and read(output/"evaluation-plan.json") != ep:
            raise ValueError("Training plan changed; use a new evaluation output directory.")
        write(output/"evaluation-plan.json",ep)
        run_jobs(args,root,output,p,jobs)


if __name__ == "__main__":
    main()
