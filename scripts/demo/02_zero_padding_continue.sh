#!/usr/bin/env bash
# Expand the trained source checkpoint with Zero-Padding, then continue training.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
demo_train zero_padding "$@"
