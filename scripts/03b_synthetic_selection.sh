#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
: "${MODEL_DIR:?Set MODEL_DIR to local Qwen model/tokenizer directory}"
# Requires hypothesis weights fitted using REAL, reliable FinQA DEV model errors.
python -m hidepilot generate-pool --out outputs/finqa/synthetic_train_pool.jsonl \
  --per-template "${PER_TEMPLATE:-60}" --seed "${GEN_SEED:-42}"
python -m hidepilot select --pool outputs/finqa/synthetic_train_pool.jsonl \
  --weights outputs/finqa/hypotheses.json --out outputs/finqa/synthetic_arms \
  --budget "${BUDGET:-128}" --seed "${SEED:-42}"
python -m hidepilot token-audit \
  --arms outputs/finqa/synthetic_arms/random.jsonl \
         outputs/finqa/synthetic_arms/structural_hard.jsonl \
         outputs/finqa/synthetic_arms/g5_disagreement.jsonl \
         outputs/finqa/synthetic_arms/g5_weakness.jsonl \
         outputs/finqa/synthetic_arms/hide.jsonl \
  --model "$MODEL_DIR" --out outputs/finqa/synthetic_token_report.json \
  --max-length "${MAX_LENGTH:-2048}" --tolerance "${TOKEN_TOLERANCE:-0.05}" --steps "${STEPS:-30}" --seed "${SEED:-42}"
