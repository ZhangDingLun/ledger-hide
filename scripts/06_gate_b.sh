#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Expect a frozen manifest of paired predictions from 3 independent seeds.
# Example file at configs/gate_b_manifest.example.json documents shape.
: "${GATE_B_MANIFEST:?Set GATE_B_MANIFEST to the real manifest JSON with independent DEV_EVAL predictions}"
python -m hidepilot gate-b --manifest "$GATE_B_MANIFEST" --out outputs/finqa/gate_b.json \
  --min-seeds "${MIN_SEEDS:-3}" --min-gain "${MIN_GAIN:-0.02}"
