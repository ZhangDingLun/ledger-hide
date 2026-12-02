#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${FINQA_DIR:?Set FINQA_DIR to the original FinQA dataset directory; no auto download}"
python -m hidepilot prepare-finqa --finqa-dir "$FINQA_DIR" --out outputs/finqa --splits train dev
python -m hidepilot filter-overlap --train outputs/finqa/train.jsonl \
  --dev outputs/finqa/dev.jsonl --out outputs/finqa/train_disjoint.jsonl \
  --report outputs/finqa/leakage.json
python -m hidepilot split-calibration --dev outputs/finqa/dev.jsonl \
  --out outputs/finqa --seed "${SPLIT_SEED:-42}" \
  --calibration-fraction "${CAL_FRACTION:-0.5}"
echo 'DONE: official FinQA import, all-DEV report-family filter, and family-disjoint DEV_CAL/DEV_EVAL.'
echo 'Review: outputs/finqa/import_manifest.json, leakage.json, dev_split_manifest.json'
