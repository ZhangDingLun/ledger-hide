# Validation status — v0.2.1 (2026-12-02)

## Actually executed in the review environment

- Python 3.13.5: `PYTHONPATH=src python -m pytest -q`: **58 passed** (56 original + 2 added regression tests).
- `bash scripts/00_cpu_smoke.sh`: PASS; synthetic fixture explicitly blocked from scientific admission (`SYNTHETIC_DEMO_NOT_RESEARCH`). The synthetic fixture also yielded 100% HIDE/G5 overlap; this is not real-model evidence.
- `python -m compileall -q src`: PASS.
- `bash -n` on every shell script: PASS (syntax only).

## Not executed or established

- GitHub remote upload/CI: read-only repository access, no write authorization. CI is configured for Python 3.10/3.11 but those versions were not used in this local review.
- Actual official FinQA full-dataset import, official predicted-program evaluation, Qwen GPU inference, tokenizer budget audit and LoRA are not verified.
- All scientific claims remain unadmitted. See `RELEASE_AUDIT.md` for missing or partial mechanisms and the independent-review requirement.
