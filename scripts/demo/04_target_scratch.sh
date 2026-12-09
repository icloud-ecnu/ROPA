#!/usr/bin/env bash
# Randomly initialize the expanded target architecture; no source weights loaded.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
demo_train target "$@"
