# Shared implementation; users run the five numbered .sh entry points.
DEMO_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$DEMO_PROJECT_ROOT"
ENV_NAME="${ENV_NAME:-ropa-demo}"
DEMO_DIR="${DEMO_DIR:-$DEMO_PROJECT_ROOT/runs/four-way-demo}"

demo_conda_hook() {
  [[ "$ENV_NAME" =~ ^[a-zA-Z0-9_-]+$ && "$ENV_NAME" != base && "$ENV_NAME" != root ]] || {
    echo 'Use a dedicated ENV_NAME, not base/root.' >&2; return 2;
  }
  local executable="${CONDA_EXE:-}" base candidate
  if [[ -z "$executable" ]]; then executable="$(type -P conda || true)"; fi
  if [[ -z "$executable" ]]; then
    for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda"; do
      if [[ -x "$candidate" ]]; then executable="$candidate"; break; fi
    done
  fi
  [[ -x "$executable" ]] || { echo 'Install Conda first, or set CONDA_EXE=/absolute/path/bin/conda.' >&2; return 2; }
  base="$("$executable" info --base)"
  set +u
  source "$base/etc/profile.d/conda.sh"
  set -u
}

demo_activate() {
  set +u
  if ! conda activate "$ENV_NAME"; then
    set -u
    echo 'Environment unavailable. Run scripts/demo/00_prepare.sh first.' >&2
    return 2
  fi
  set -u
  python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Python 3.10 required"'
}

demo_train() {
  local stage="$1"
  shift
  demo_conda_hook
  demo_activate
  local extra=()
  if [[ -n "${SOURCE_CHECKPOINT:-}" ]]; then extra+=(--source-checkpoint "$SOURCE_CHECKPOINT"); fi
  python -m ropa.demo "$stage" --work-dir "$DEMO_DIR" \
    --gpus "${GPUS:-0,1}" --steps "${STEPS:-5}" --seq-length "${SEQ_LENGTH:-256}" \
    --seed "${SEED:-1234}" "${extra[@]}" "$@"
}
