#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to local model/tokenizer directory}"
[[ -s outputs/finqa/train_base_pred.jsonl ]] || { echo "STOP: run scripts/02b_infer_model_hard.sh first" >&2; exit 2; }
python -m hidepilot select --pool outputs/finqa/train_disjoint.jsonl \
  --weights outputs/finqa/hypotheses.json --out outputs/finqa/arms \
  --baseline-pred outputs/finqa/train_base_pred.jsonl \
  --budget "${BUDGET:-64}" --seed "${SEED:-42}"
python -m hidepilot token-audit --arms \
  outputs/finqa/arms/random.jsonl \
  outputs/finqa/arms/structural_hard.jsonl \
  outputs/finqa/arms/model_hard.jsonl \
  outputs/finqa/arms/g5_disagreement.jsonl \
  outputs/finqa/arms/g5_weakness.jsonl \
  outputs/finqa/arms/hide.jsonl \
  --model "$MODEL_DIR" --out outputs/finqa/token_report.json \
  --max-length "${MAX_LENGTH:-2048}" \
  --tolerance "${TOKEN_TOLERANCE:-0.05}" \
  --steps "${STEPS:-30}" --seed "${SEED:-42}"
python - <<'PY'
import json
x=json.load(open('outputs/finqa/token_report.json'))
if x['status'] != 'PASS':
    raise SystemExit('STOP: scheduled training token or gold-label budgets mismatch; see token_report.json')
print('PASS: six arms are matched within the predeclared token tolerance.')
PY
