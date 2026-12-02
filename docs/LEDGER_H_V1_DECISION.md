# LEDGER-H final pilot specification (2026-12-02)

**Status:** method candidate / not scientifically admitted. This document summarizes testable commitments, not experiment results.

## Motivation

Verified finance programs can tell us whether generated numerical answers are correct; verification does not show whether a training task is useful. Traditional weakness curricula select tasks using coarse categories (period, sign, scope, etc.) or hardness. HIDE asks whether a task's ability to distinguish multiple **behaviorally supported wrong programs** from a verified correct program predicts better *post-update* generalization.

## What comes from LEDGER vs what is proposed

**Inherited:** verified program execution, provenance and unit caution, alternative-program G5 diagnostic, error taxonomy, independent evaluation, weak curriculum baselines. The original LEDGER proposal already described a wrong-program set and a Proposer-Solver-Auditor self-improvement loop.

**Hypothesized increment:** current-solver behavioral calibration of wrong program weights followed by output-partition-based training task selection, and (only after single-round validation) recalibration across self-improvement rounds. Hypothesis elimination and disagreement are not new individually.

## Current exploratory pilot algorithm

This is the entropy-based implementation, not the final research plan’s weighted-mass/redundancy/cost formulation. See `RELEASE_AUDIT.md`.

1. Load verified official financial programs with report and data provenance.
2. Create a bounded set of executable, typed wrong-program candidate mutations; treat mutants as plausible alternatives, **not known neural internals**.
3. Use only `dev_cal` predictions to increment the weights of mutants whose computed output matches a model error. Report uncertainty and independent error families; reject low support.
4. On the same `train_disjoint` pool, run Random, ModelHard, StructuralHard, G5Disagreement, G5Weakness and HIDE; audit selection overlap, token counts, Gold availability and source leakage.
5. If Gate A says the mechanism is distinct, run small matched LoRA arms, then check held-out official question accuracy and rule-fault patterns, using no data from `dev_eval` to fit weights.
6. Allow second-round dynamic recalibration only if **first-round positive results remain after full G5 and simple strong controls**, and added model calls are included in cost.

## Method boundary

The pilot's HIDE score is entropy of the gold/mutant **answer partition** under a 0.5 mass for verified gold and a 0.5 weighted prior over mutant categories. An inapplicable mutant has the gold answer outcome for that task, so longer programs cannot gain an artificial prior merely from more available mutants. This is a *selection heuristic*: entropy is not a mathematical guarantee of gradient gain, rule learning, or future correction.

`g5_disagreement` counts different result buckets without weights; `g5_weakness` ranks sum of calibrated applicable error categories independent of result partitions. Both are **reproducible proxies for LEDGER's G5 + weakness design**, not a claim that the original proposed research had one unique executable implementation. If performance is tied, treat new method's independent contribution as unproven.

## Go/stop decisions

- **Gate 0**: official original Gold import, grammar and output protocol. STOP if source, parsing or format fails.
- **Gate A**: at least 15 compatible errors and 3 report families with behaviorally compatible erroneous program outputs; no cal/eval/train leakage; selection not near-equivalent to G5/hard; exact scheduled Token Audit PASS. STOP otherwise.
- **Gate B**: same-seed matched SFT under fixed candidates, labels and updates, ≥3 seeds; HIDE must improve independently over G5, hard and random, and must preserve old real-task ability. If not, STOP.
- **Formal Method**: require an independent second domain / program family, semantics audit of role/definition errors, matched learning-value strong baselines, cluster confidence intervals and total generation/verification/training costs; only then consider multi-round RSI.

## Deferred ideas (separate research proposals)

- **SCOPE**: determine whether a question admits more than one legitimate finance formula, and actively acquire specification/evidence to disambiguate. Needs separately verified formula applicability Gold.
- **DIAG-EVO**: active intervention selection to diagnose tool/retrieval/program/format failure. Needs real environment defects with known causes and true repair benefit beyond fixed tests.

## Negative evidence preserved

EAGLE source audit did not add practical value over clean recheck; CIR lacked truly beneficial Harness edits; S1 was evaluation blocked, S2 never trained and had severe prompt/format protocol failure. Do not revive those lines as verified positive mechanism evidence.
