# v0.2.1 release audit

## Research status

METHOD_CANDIDATE_NOT_ADMITTED. This is an executable pilot, not a completed paper method. The December 2 research plan remains authoritative; the full private plan is not redistributed in this public-source package. No model inference or training was performed for this release.

| Requirement | Implementation | Status |
|---|---|---|
| CPU package / test suite / CI configuration | `pyproject.toml`, `tests/`, `00_cpu_smoke.sh`, GitHub Actions | locally tested; remote CI not run |
| FinQA restricted executable Gold | `finqa.py`, `program.py`, `01_prepare_finqa.sh` | fixture-tested; actual official dataset not processed |
| Real frozen direct inference | `02_model_smoke.sh`, `02_infer_dev.sh`, `02b_infer_model_hard.sh`, `02c_infer_heldout.sh` | implementation only; GPU unverified |
| Behavior compatibility | `hypotheses.py`, `transfer.py` | fractional matching and held-out conditional log-mass proxy; not internal causal attribution or full cross-fitting |
| G5 / HIDE selectors | `selection.py`, `03_select_and_audit.sh` | operational proxies; HIDE uses weighted partition entropy, not the final weighted-mass minus redundancy/cost formula; G5 weakness does not fully implement skill/coverage quotas |
| Gate A | `admission.py`, `gates.py`, `03_gate_a.sh` | 15 errors / 3 families / 95% valid; input hashes and exact arm membership; requires independent review, no actual GO |
| Gate B | `training.py`, `gate_b.py`, `04`–`06` scripts | single-adapter LoRA and descriptive direct-answer comparisons; actual GPU, independent seeds, matched total compute, and scientific effects unverified |
| Official program scoring / program-first / evidence typing | not implemented | BLOCKED for formal paper |
| Company/template OOD, rule-choice accuracy, retention and cost ledger | partial report-family split and numeric bootstrap only | BLOCKED for formal paper |
| B7 gradient alignment and B6 dynamic RSI | deferred | do not run before actual Gate B scientific admission |

## Human review before Gate A

The program deliberately refuses admission without a review artifact. This is not a substitute for independent review. A reviewer must inspect actual official Gold provenance, the arithmetic mutants' semantic admissibility (including ambiguous definitions and collisions), the Direct/Program-first protocol and its real outputs, the split and company/template leakage, model revision and budgets, and whether the proposed method is meaningfully distinct from G5. The repository does **not** implement a full semantic classifier or Program-first runner. If these checks cannot be performed, record STOP, not PASS.

1. Run the real data preparation and frozen inference scripts, then selection and token audit.
2. Run `bash scripts/03_gate_a.sh` to obtain a STOP report and the actual `source_hashes` in `outputs/finqa/gate_a.json`.
3. Only after an independent review has actually passed, use `configs/semantic_review.example.json` as a schema for a private local review file. Replace nulls with the exact hashes from the report and record the reviewer and a real audit report reference. Do not commit the completed review or invent a sign-off. The tool checks binding, not the truth of the review.
4. Re-run `SEMANTIC_REVIEW=outputs/finqa/semantic_review.json bash scripts/03_gate_a.sh`. STOP means no training. Any GO is permission for a manually reviewed *pilot*, not a scientific conclusion.

Gate B requires six-arm results at ≥3 seeds in this release; the initial four-arm pilot specified by the research plan is deliberately exploratory and cannot produce a scientific GO here. Existing `compare` can report report-family-clustered paired numeric proxy CIs. Full paper-grade cost, seed provenance, OOD and rule-level measurements require further implementation and verification. Preserve every seed's exact manifests before reselecting.
