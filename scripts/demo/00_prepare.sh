#!/usr/bin/env bash
# Environment + real TinyLlama configuration/tokenizer + a small real C4 corpus.
# Does not download pretrained model weights and does not train.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.bash"
demo_conda_hook
set +u
if conda activate "$ENV_NAME" 2>/dev/null; then
  if [[ "${REUSE_ENV:-0}" != 1 ]]; then
    echo "Environment $ENV_NAME exists. Set REUSE_ENV=1 to permit dependency installation, or choose another ENV_NAME."
    exit 2
  fi
else
  conda create -n "$ENV_NAME" python=3.10 pip -y
fi
set -u
demo_activate
export PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL=""
export PIP_INDEX_URL="${ROPA_PYPI_INDEX_URL:-https://pypi.org/simple}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-60}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
python -m pip install --upgrade pip
if ! python -c 'import torch; assert torch.__version__.split("+")[0] == "2.6.0" and torch.version.cuda == "12.4"' 2>/dev/null; then
  python -m pip install torch==2.6.0 --index-url "${ROPA_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
fi
python -m pip install -r requirements.txt -r requirements-data.txt
python -m pip install -e .
python -m pip check
python -m ropa.demo prepare --work-dir "$DEMO_DIR" --documents "${DOCUMENTS:-256}" "$@"
