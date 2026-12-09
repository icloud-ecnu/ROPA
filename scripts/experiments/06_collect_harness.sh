#!/usr/bin/env bash
set -Eeuo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_root"
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT to the training output directory.}"
exec "${PYTHON:-python}" -m ropa.harness_experiments collect --root "$EXPERIMENT_ROOT" "$@"
