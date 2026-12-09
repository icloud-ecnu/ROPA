#!/usr/bin/env bash
# Randomly initialize the real TinyLlama-1.1B architecture, then train.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
demo_train source "$@"
