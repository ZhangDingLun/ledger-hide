#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_DIR:?Set MODEL_DIR to local model path}"
: "${ARM:?Set ARM to random, model_hard, structural_hard, g5_disagreement, g5_weakness, hide}"
[[ "${GPU_APPROVED:-NO}" == YES && "${TRAIN_APPROVED:-NO}" == YES ]] || { echo 'Research/cluster authorization missing' >&2; exit 2; }
case "$ARM" in random|model_hard|structural_hard|g5_disagreement|g5_weakness|hide) ;; *) echo 'Unknown arm' >&2; exit 2;; esac
python -m hidepilot train-lora \
  --examples "outputs/finqa/arms/${ARM}.jsonl" --out "runs/${ARM}_seed${SEED:-42}" \
  --model "$MODEL_DIR" --token-report outputs/finqa/token_report.json \
  --admission outputs/finqa/admission.json \
  --gate-a outputs/finqa/gate_a.json \
  --arm "$ARM" --seed "${SEED:-42}" --steps "${STEPS:-30}" \
  --max-length "${MAX_LENGTH:-2048}" --rank "${RANK:-8}" \
  --allow-gpu --allow-training \
  --min-free-gib "${MIN_FREE_GIB:-12}" --max-gpu-util "${MAX_GPU_UTIL:-20}"
