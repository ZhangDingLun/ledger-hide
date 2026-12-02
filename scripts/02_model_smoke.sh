#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to an existing local model directory}"
[[ "${GPU_APPROVED:-NO}" == YES ]] || { echo 'GPU scheduler approval missing' >&2; exit 2; }
python -m hidepilot infer --examples outputs/finqa/dev_cal.jsonl \
  --out outputs/finqa/cal_smoke_pred.jsonl \
  --model "$MODEL_DIR" --allow-gpu --limit 8 \
  --min-free-gib "${MIN_FREE_GIB:-12}" --max-gpu-util "${MAX_GPU_UTIL:-20}"
echo 'Smoke only: do NOT fit hypotheses or claim Gate A from 8 outputs.'
