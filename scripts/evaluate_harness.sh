#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/evaluate_harness.sh CHECKPOINT NEW_OUTPUT_DIRECTORY [extra lm_eval arguments]" >&2
  exit 2
fi
MODEL="$1"
OUTPUT="$2"
shift 2
if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite $OUTPUT" >&2
  exit 2
fi
# Keep metric names and prompt settings fixed when comparing methods.
TASKS="${TASKS:-arc_easy,arc_challenge,hellaswag,lambada_openai,piqa,winogrande,sciq,logiqa,logiqa2,openbookqa}"
exec "${PYTHON:-python}" -m lm_eval --model hf \
  --model_args "pretrained=$MODEL,dtype=bfloat16" \
  --tasks "$TASKS" --num_fewshot 0 --batch_size "${BATCH_SIZE:-4}" \
  --device "${DEVICE:-cuda:0}" --seed 0,1234,1234,1234 \
  --output_path "$OUTPUT" --log_samples "$@"

