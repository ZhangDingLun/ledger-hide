#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to frozen local model}"
[[ "${GPU_APPROVED:-NO}" == YES ]] || { echo 'GPU scheduler approval missing' >&2; exit 2; }
python -m hidepilot infer --examples outputs/finqa/dev_eval.jsonl --out outputs/finqa/heldout_base_pred.jsonl --model "$MODEL_DIR" --allow-gpu --min-free-gib "${MIN_FREE_GIB:-12}" --max-gpu-util "${MAX_GPU_UTIL:-20}"
python -m hidepilot audit-transfer --calibration outputs/finqa/dev_cal.jsonl --evaluation outputs/finqa/dev_eval.jsonl --predictions outputs/finqa/heldout_base_pred.jsonl --weights outputs/finqa/hypotheses.json --out outputs/finqa/heldout_behavior.json
