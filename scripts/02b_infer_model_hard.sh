#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to frozen local model}"
[[ "${GPU_APPROVED:-NO}" == YES ]] || { echo 'GPU scheduler approval missing' >&2; exit 2; }
python -m hidepilot infer --examples outputs/finqa/train_disjoint.jsonl \
  --out outputs/finqa/train_base_pred.jsonl --model "$MODEL_DIR" --allow-gpu \
  --min-free-gib "${MIN_FREE_GIB:-12}" --max-gpu-util "${MAX_GPU_UTIL:-20}"
