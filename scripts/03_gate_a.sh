#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m hidepilot gate-a \
  --admission outputs/finqa/admission.json \
  --selection outputs/finqa/arms/selection_manifest.json \
  --calibration outputs/finqa/dev_cal.jsonl \
  --evaluation outputs/finqa/dev_eval.jsonl \
  --train outputs/finqa/train_disjoint.jsonl \
  --transfer outputs/finqa/heldout_behavior.json \
  --review "${SEMANTIC_REVIEW:-outputs/finqa/semantic_review.json}" \
  --out outputs/finqa/gate_a.json
python - <<'PY'
import json
x=json.load(open('outputs/finqa/gate_a.json'))
print('Gate A:', x['status'], x['reasons'])
if x['status'] != 'GATE_A_GO_TO_MANUAL_LORA_DECISION':
    raise SystemExit('STOP: no GPU training is admitted.')
PY
