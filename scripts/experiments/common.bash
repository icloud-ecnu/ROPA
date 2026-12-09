# Source this helper; execute the four numbered training scripts instead.
EXPERIMENT_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$EXPERIMENT_PROJECT_ROOT"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$EXPERIMENT_PROJECT_ROOT/results/llama11b-seed1234}"
CONFIG="${CONFIG:-$EXPERIMENT_PROJECT_ROOT/configs/llama11b.json}"
PYTHON="${PYTHON:-python}"

run_experiment() {
  local stage="$1"
  shift
  command -v "$PYTHON" >/dev/null || { echo 'Activate the prepared Python 3.10 environment first.' >&2; return 2; }
  "$PYTHON" -c 'import sys, torch, transformers, accelerate; assert sys.version_info[:2] == (3,10); assert torch.__version__.split("+")[0] == "2.6.0"; assert transformers.__version__ == "4.44.2"; assert accelerate.__version__ == "1.2.1"'
  local extra=()
  if [[ -n "${RESUME:-}" ]]; then extra+=(--resume "$RESUME"); fi
  if [[ "${ACKNOWLEDGE_PADDING:-0}" == 1 ]]; then extra+=(--acknowledge-padding); fi
  "$PYTHON" -m ropa.experiment "$stage" --root "$EXPERIMENT_ROOT" --config "$CONFIG" \
    --gpus "${GPUS:-0,1,2,3}" --stop-after "${STOP_AFTER:-0}" "${extra[@]}" "$@"
}
