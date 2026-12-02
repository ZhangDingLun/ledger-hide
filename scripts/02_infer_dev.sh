#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to an existing local model directory}"
[[ "${GPU_APPROVED:-NO}" == YES ]] || { echo 'GPU scheduler approval missing' >&2; exit 2; }
[[ "${LIMIT:-0}" == 0 ]] || { echo 'Calibration must cover all frozen calibration records. For 8-sample protocol smoke use 02_model_smoke.sh.' >&2; exit 2; }
python -m hidepilot infer --examples outputs/finqa/dev_cal.jsonl \
  --out outputs/finqa/cal_pred.jsonl --model "$MODEL_DIR" --allow-gpu \
  --min-free-gib "${MIN_FREE_GIB:-12}" --max-gpu-util "${MAX_GPU_UTIL:-20}"
python -m hidepilot fit-hypotheses --dev outputs/finqa/dev_cal.jsonl \
  --pred outputs/finqa/cal_pred.jsonl --out outputs/finqa/hypotheses.json
python -m hidepilot admission --dev outputs/finqa/dev_cal.jsonl \
  --pred outputs/finqa/cal_pred.jsonl --weights outputs/finqa/hypotheses.json \
  --out outputs/finqa/admission.json
python - <<'PY'
import json
x=json.load(open('outputs/finqa/admission.json'))
if x['status'] != 'READY_FOR_MANUAL_TRAINING_DECISION':
    raise SystemExit('STOP: calibration failed scientific admission, see outputs/finqa/admission.json')
print('Calibration evidence gate passed; still requires Gate A G5/selection/leakage audit.')
PY
