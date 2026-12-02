#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to same local base model}"
: "${ARM:?Set ARM name}"
[[ "${GPU_APPROVED:-NO}" == YES ]] || { echo 'GPU scheduler approval missing' >&2; exit 2; }
SPLIT="${SPLIT:-dev_eval}"
[[ "$SPLIT" == dev_eval || "$SPLIT" == test ]] || { echo 'Allowed: dev_eval, test; dev_cal cannot be evaluation' >&2; exit 2; }
[[ "$SPLIT" != test || "${BLIND_TEST_APPROVED:-NO}" == YES ]] || { echo 'Blind test needs separate approval' >&2; exit 2; }
python -m hidepilot infer --examples "outputs/finqa/${SPLIT}.jsonl" \
  --out "outputs/finqa/${SPLIT}_${ARM}_seed${SEED:-42}_pred.jsonl" \
  --model "$MODEL_DIR" --adapter "runs/${ARM}_seed${SEED:-42}" --allow-gpu \
  --min-free-gib "${MIN_FREE_GIB:-12}" --max-gpu-util "${MAX_GPU_UTIL:-20}"
