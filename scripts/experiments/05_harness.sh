#!/usr/bin/env bash
set -Eeuo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_root"
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT to the completed training output directory.}"
extra=()
if [[ "${ALLOW_DATASET_CODE:-0}" == 1 ]]; then extra+=(--allow-dataset-code); fi
exec "${PYTHON:-python}" -m ropa.harness_experiments run --root "$EXPERIMENT_ROOT" \
  --gpu "${EVAL_GPU:-0}" --batch-size "${EVAL_BATCH_SIZE:-1}" "${extra[@]}" "$@"
