#!/usr/bin/env bash
# Expand the same trained source with local-DP ROPA, then continue training.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
demo_train ropa "$@"
