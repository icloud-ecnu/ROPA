# ROPA: RoPE Phase-Factor Approximation

Research code for expanding the Q/K head dimension of RoPE-based language
models. ROPA groups target frequencies, fits complex phase coefficients with
a local subset dynamic program, and incorporates the coefficients into static
Q/K weights. No position-dependent correction is added to model forward passes.

**Publication-preparation snapshot.** The authors' license is pending; see
[LICENSE_STATUS.md](LICENSE_STATUS.md). No models, datasets, or access tokens
are included. This folder is standalone and does not import the original
research workspace.

[中文说明](README_zh.md) ·
[Reproducibility](docs/REPRODUCIBILITY.md) ·
[Known issues](docs/KNOWN_ISSUES.md) ·
[Validation](docs/VALIDATION.md)

> Important: current local-DP code and historical heuristic ROFT experiments
> are separated. Pure zero-padding also leaves some added FFN units with zero
> gradients. Read the linked documents before launching expensive training.
> Step-0 preservation is not evidence that all added capacity is trainable.

## 1. Environment

Tested with Python 3.10, PyTorch 2.6.0, and Transformers 4.44.2.
The Transformers pin matters because the construction and streamed diagnostics
use model internals. Linux with CUDA is the intended training environment.

```bash
conda create -n ropa python=3.10 -y
conda activate ropa
python -m pip install --upgrade pip
# Choose a CUDA wheel compatible with your driver. This is the CUDA 12.4 example.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .
```

For CPU-only smoke tests, replace the PyTorch installation command with:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Refer to [official PyTorch wheels](https://pytorch.org/get-started/previous-versions/)
for other CUDA variants. Do not install all CUDA variants together.
No FlashAttention, DeepSpeed, or remote custom model code is required.

## 2. Source checkpoint and data

Supply a Hugging Face checkpoint directory containing model weights, config,
and tokenizer files. Standard Qwen2 and Llama architectures with uniform even
head dimensions are supported, including their GQA configuration. Source
weights are read, not modified.

For a demonstration, a public Qwen2-0.5B or TinyLlama checkpoint can be supplied
as an HF identifier. To reproduce a particular training experiment, use its
actual source checkpoint, not an arbitrary public checkpoint.

Training/evaluation text should be UTF-8, one document per nonempty line.
EOS is appended and documents are packed into fixed-length sequences.
Quote file globs so the loader resolves them consistently.

```bash
SOURCE=/path/to/source-checkpoint
DATA='/path/to/corpus/*.txt'
```

The examples assume source head dimension 64. The exporter validates the model
and records actual source/target parameter counts in `expansion.json`.
Output directories must be new; existing runs are not overwritten.

### Download real C4 training data (step by step)

The repository includes `ropa.prepare_c4`, which streams the
[English C4 dataset](https://huggingface.co/datasets/allenai/c4), extracts the
`text` field, and writes UTF-8 `c4-*.txt` shards. Each document is flattened to
one line, matching the training loader. This does not download the whole corpus
or any model weights and does not use a GPU. Internet access to Hugging Face is
required. Follow the dataset's license and usage conditions; do not commit data
or credentials to GitHub.

**1. Install the optional data dependency** from the repository root, after
creating the environment in Section 1:

```bash
conda activate ropa
python -m pip install -r requirements-data.txt
```

**2. Start with a small real-data test** (5,000 nonempty documents):

```bash
python -m ropa.prepare_c4 \
  --output data/c4-demo --max-documents 5000 --progress-every 1000
```

Wait for `Complete:`. `data/c4-demo/manifest.json` must have
`"status": "complete"`. The manifest records the exact dataset commit,
selection/preprocessing, document count, uncompressed bytes, and shard hashes.
The output directory must not already exist. On failure or interruption, shards
remain `.partial`; do not train on them. There is currently no automatic resume:
keep the failed directory for inspection and retry with a new output directory.

**3. Point training at the prepared files** by replacing the artificial-data
argument in your working training command:

```bash
--data "data/c4-demo/c4-*.txt"
```

This line is an argument to `scripts/train.sh`, not a standalone shell command.
Keep the quotes. No additional JSON parsing or data conversion is needed.
The loader tokenizes documents, appends EOS, packs fixed-length sequences, and
the trainer uses the tokens as causal-language-model labels. Too little data
for the sequence length and number of workers produces an explicit error.

**4. Choose a larger budget when the workflow works.** Choose exactly one of
the three amount options per command:

| Option | Meaning | Example |
| --- | --- | --- |
| `--max-documents` | Nonempty document count | `5000` |
| `--target-gib` | Uncompressed output size, 1 GiB = 2^30 bytes | `10` |
| `--target-tokens` | Tokens counted with the training tokenizer, including EOS | `150000000` |

For example, prepare about 150 million tokens using the local TinyLlama
tokenizer (change the path to your actual checkpoint):

```bash
python -m ropa.prepare_c4 \
  --output data/c4-tinyllama-150m \
  --target-tokens 150000000 \
  --tokenizer checkpoints/tinyllama-1.1b \
  --shard-mib 256 --progress-every 10000
```

Or download about 10 GiB without spending CPU time counting tokens:

```bash
python -m ropa.prepare_c4 \
  --output data/c4-10gib --target-gib 10 --shard-mib 1024
```

Token counting is optional for document/byte budgets and mandatory for token
budgets. It uses the **same function as training**, with no automatic special
tokens, a 65,536-token per-document limit, and one appended EOS. Use the same
tokenizer for preparation and training; changing model/tokenizer can change
the count. Raw text is retained even when tokenization truncates a long document.
Counts cover tokens before packing; the incomplete final sequence is dropped
on each corpus pass. Byte/token targets and shard sizes may be exceeded by one
document to preserve document boundaries. Download traffic and cache use need
not equal output size. The script takes documents in dataset order, without
shuffle; it is a deterministic subset, not a randomly sampled corpus.

Plan data by the training budget, not parameter count alone:

```text
input tokens = steps × GPU count × batch-size × grad-accum × seq-length
```

For 10,000 steps, four GPUs, three sequences per GPU, no accumulation, and
length 1024, this is 122,880,000 input tokens. A 150-million-token preparation
budget gives some headroom. The loader repeats the corpus if needed, so a small
download can test the workflow but does not provide that many unique tokens.
Paired baseline/ROPA runs should reuse the same prepared data. Use a separate
output directory and `--split validation` for held-out evaluation data; do not
treat a prefix of the training split as held-out data.

For long downloads, run the preparation command inside tmux (see Section 5).
`--revision` can pin a recorded dataset commit, `--cache-dir` controls the
datasets cache, and `--help` lists all options. Local tokenizer files should be
kept unchanged for reproducibility; for remote tokenizers, pin
`--tokenizer-revision` to a commit as well.

## 3. Export initialized target models

### Integer-ratio: head dimension 64 to 128

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m ropa.expand \
  --source "$SOURCE" --method ropa --target-head-dim 128 \
  --length 8 --alpha 0 --radius 1 --output outputs/ropa-integer

python -m ropa.expand \
  --source "$SOURCE" --method cloning --target-head-dim 128 \
  --output outputs/cloning-integer
```

### Non-integer-ratio: head dimension 64 to 96

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m ropa.expand \
  --source "$SOURCE" --method ropa --target-head-dim 96 \
  --length 8 --alpha 0.001 --radius 2 --output outputs/ropa-noninteger

python -m ropa.expand \
  --source "$SOURCE" --method zero_padding --target-head-dim 96 \
  --output outputs/padding-noninteger
```

ROPA and its corresponding baseline share non-Q/K construction. At 2x this
uses cloning; otherwise it uses padding. Current cloning supports only 2x.
`--max-band-width` defaults to 16 as a guard against expensive exponential
search. An infeasible radius fails explicitly.

Each export contains HF weights, config, tokenizer, and `expansion.json`,
including groups, coefficients, residual/penalty, timing, and method provenance.

### Exploratory TinyLLaMA ~11B

For the investigated TinyLLaMA configuration, use `--target-head-dim 212`
with padding-mode ROPA or `zero_padding`. This creates approximately 11.07B
parameters, not a 10x head dimension. See the parameter/memory and trainability
notes in [Reproducibility](docs/REPRODUCIBILITY.md). No completed 11B training
result or H100 time estimate is implied by this export option.

## 4. Paired preservation diagnostics before training

Evaluate both methods with the same source, tokenizer, and text:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m ropa.evaluate \
  --source "$SOURCE" --target outputs/ropa-noninteger --data "$DATA" \
  --seq-length 1024 --sequences 8 --device cuda:0 \
  --output outputs/diagnostics-ropa

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m ropa.evaluate \
  --source "$SOURCE" --target outputs/padding-noninteger --data "$DATA" \
  --seq-length 1024 --sequences 8 --device cuda:0 \
  --output outputs/diagnostics-padding
```

The evaluator uses FP32 eager attention and streams layers onto the device.
It reports post-softmax total variation per layer/head, relative module and
layer-output errors, and causal-LM loss. Hidden outputs are compared with
`[x,x]` for cloning or `[x,0]` for padding. These are end-to-end forward
diagnostics, not matched-input module tests.

Outputs: `summary.json`, `heads.json`, `modules.json`, `losses.json`,
`tokens.json`, and `arguments.json`. Do not publish token/sample files from
private data. Enough text must be supplied to avoid repeating sequences.

## 5. Training

### New: four-A100 TinyLlama-1.1B to approximately 11B protocol

**Running these experiments for the authors? Start with the
[Chinese operator handoff guide](README_RUN_EXPERIMENTS_zh.md)** for the
experiment-to-script mapping, commands, run order, and files to return.

For source-from-scratch, Zero-Padding continuation, ROPA continuation, and
target-from-scratch, use [the step-by-step experiment guide](scripts/experiments/README.md).
Its four scripts live in `scripts/experiments/`, with a shared plan in
`configs/llama11b.json`. This separate trainer adds finite version-pinned C4
data, held-out loss, optimizer/RNG checkpoints, resource checks, and report
collection. The simpler trainer documented below remains unchanged.
The new workflow has offline CPU tests, **not a completed 11B four-A100 run**;
perform the resource check and pilot before committing GPU time.

### Four-GPU continued pretraining

```bash
CUDA_VISIBLE_DEVICES=1,2,3,5 NPROC=4 bash scripts/train.sh \
  --model outputs/ropa-integer --data "$DATA" --output outputs/train-ropa-integer \
  --steps 10000 --seq-length 1024 --batch-size 3 --grad-accum 1 \
  --lr 2e-5 --warmup-steps 100 --precision bfloat16 \
  --distributed fsdp --gradient-checkpointing --save-every 2000
```

GPU IDs are examples; choose idle devices. `scripts/train.sh` defaults to
PCI bus ordering and uses a single-node `torchrun` launcher. Set `NPROC` to
the number of visible GPUs. An 8-GPU run doubles the global batch if all other
arguments stay the same; adjust/document the training protocol accordingly.

For the non-integer export, change `--model` and `--output` and append
`--acknowledge-zero-padding` **only after reviewing the zero-gradient caveat**.
Run the matching baseline separately with otherwise identical settings.

Global batch = GPU count x `--batch-size` x `--grad-accum`.
The defaults use AdamW, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1,
gradient clipping 1.0, warmup, and linear learning-rate decay. The BF16 route
loads model parameters in BF16, following the existing trainer; it is not an
FP32-master-parameter training claim.

### Target-from-scratch control

Reuse the target configuration but initialize random weights:

```bash
CUDA_VISIBLE_DEVICES=1,2,3,5 NPROC=4 bash scripts/train.sh \
  --model outputs/ropa-integer --init random --data "$DATA" \
  --output outputs/train-target-scratch --steps 30000 \
  --seq-length 1024 --batch-size 3 --warmup-steps 100 \
  --precision bfloat16 --distributed fsdp --gradient-checkpointing --save-every 2000
```

For source pretraining, pass the source model/config with `--init random`
and a separate output directory. Random initialization ignores inherited
expansion provenance.

### Logs, checkpoints, and tmux

`run.json` records arguments; `train.jsonl` records training loss, learning
rate, and elapsed seconds. Intermediate exports are `checkpoint-<step>/`;
the final one is `final/`. These contain HF weights/tokenizer, **not optimizer,
RNG, or data-loader state**. There is no exact-resume feature.

```bash
tmux new -s ropa-train
conda activate ropa
# cd to this repository and run the chosen training command.
# Detach without stopping training: press Ctrl-b, then d.
# Reattach from another terminal:
tmux attach -t ropa-train
```

A new shell/tmux session needs its own environment activation and SOURCE/DATA
variables. Use `2>&1 | tee training.log` for a terminal transcript if desired;
the trainer already writes structured logs.

## 6. Downstream evaluation with LM Evaluation Harness

For the four-run 11B experiment, use [the dedicated Harness guide](scripts/experiments/HARNESS.md).
It evaluates the source plus matched-budget 6K/10K expansion checkpoints and
26K/30K scratch checkpoints, validates task/sample consistency, and exports
CSV/LaTeX drafts and a lightweight report archive. Use this update **before**
training so the scratch 26K export is retained.

Use a separate environment if the harness dependency resolver conflicts with
the pinned training stack:

```bash
conda create -n ropa-eval python=3.10 -y
conda activate ropa-eval
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-eval.txt

CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_harness.sh \
  outputs/train-ropa-integer/final outputs/harness-ropa-integer
```

The harness is pinned to the revision recorded in the research workspace.
The wrapper selects ten tasks, zero-shot evaluation, fixed evaluation seeds,
and sample logging. It does not establish training-seed variance or statistical
equivalence. Compare exactly the same task metric (e.g. `acc` versus
`acc_norm`) for every model. No new full harness benchmark was run while
preparing this folder; dataset access/downloads are required.

Inspect additional options with `python -m lm_eval --help`.
Reference: [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).

## 7. Tests

No model or dataset download is needed for the small-model tests:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

Optional two-idle-GPU smoke test (two optimizer steps, tiny synthetic model):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python tests/gpu_smoke.py
```

See [Validation](docs/VALIDATION.md) for what was actually tested.
A smoke-test pass is not a claim of complete 10K-step reproduction.

## Repository layout

```text
ropa/            Local DP, static construction, export/train/evaluate entry points
scripts/         torchrun and harness launch wrappers
tests/           Synthetic-model correctness and integration checks
legacy/          Earlier heuristic ROFT code, clearly separated from current DP
docs/            Reproducibility, limitations, validation
licenses/        Retained upstream license and acknowledgements
```

Before publishing, review [LICENSE_STATUS.md](LICENSE_STATUS.md),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and the release checklist in
[Reproducibility](docs/REPRODUCIBILITY.md). Add the verified paper citation once
its title, author list, and public identifier are finalized.
