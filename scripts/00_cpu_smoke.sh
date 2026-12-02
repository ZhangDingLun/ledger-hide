#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p outputs/demo
python -m hidepilot demo --out outputs/demo
python -m hidepilot fit-hypotheses \
  --dev outputs/demo/dev.jsonl \
  --pred outputs/demo/dev_predictions.jsonl \
  --out outputs/demo/hypotheses.json --min-explained 3
python -m hidepilot select --pool outputs/demo/train.jsonl \
  --weights outputs/demo/hypotheses.json \
  --out outputs/demo/selection --budget 6 --seed 42
python -m hidepilot split-calibration --dev outputs/demo/dev.jsonl --out outputs/demo/split
python -m hidepilot admission --dev outputs/demo/dev.jsonl \
  --pred outputs/demo/dev_predictions.jsonl \
  --weights outputs/demo/hypotheses.json \
  --out outputs/demo/admission.json
python - <<'PY'
import json
from pathlib import Path
p = Path('outputs/demo/admission.json')
a = json.loads(p.read_text())
assert a['status'] == 'BLOCKED', 'Synthetic demo must never be admitted scientifically'
assert 'SYNTHETIC_DEMO_NOT_RESEARCH' in a['reasons']
print('PASS: CPU pipeline works; synthetic demo correctly blocked from scientific admission')
PY
