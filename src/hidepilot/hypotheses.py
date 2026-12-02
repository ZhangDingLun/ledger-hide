"""Executable hypothesis mutations and deterministic diagnostic weights."""
from collections import Counter
from decimal import Decimal
from .program import Step, parse_program, execute
from .numeric import close_numeric, rounded_bucket, score_answer
from .io import read_jsonl, write_json, sha256

# Candidate *wrong programs*, not factual claims about what a model internally believes.
MUTATIONS = {
    "reverse_subtraction": ("subtract", lambda s: Step("subtract", s.right, s.left)),
    "reverse_division": ("divide", lambda s: Step("divide", s.right, s.left)),
    "subtract_to_add": ("subtract", lambda s: Step("add", s.left, s.right)),
    "add_to_subtract": ("add", lambda s: Step("subtract", s.left, s.right)),
    "divide_to_multiply": ("divide", lambda s: Step("multiply", s.left, s.right)),
    "multiply_to_divide": ("multiply", lambda s: Step("divide", s.left, s.right)),
}


def mutation_outcomes(program):
    """Only first matching step per mutation type; deterministic and bounded."""
    original = parse_program(program)
    correct, _ = execute(original)
    ret = {}
    for name, (op, mutate) in MUTATIONS.items():
        idx = next((i for i, step in enumerate(original) if step.op == op), None)
        if idx is None:
            continue
        variant = list(original)
        variant[idx] = mutate(variant[idx])
        try:
            outcome, _ = execute(variant)
        except (ValueError, ArithmeticError):
            continue
        ret[name] = {
            "outcome": str(outcome), "different": not close_numeric(correct, outcome),
            "step_index": idx, "program": ", ".join(s.text() for s in variant),
        }
    return ret


def fit_hypotheses(dev_examples, dev_predictions, out, min_explained=3, min_error_families=3):
    """Use DEV (not blind Test) predictions; fit prior weights on observed errors."""
    pred_rows = list(read_jsonl(dev_predictions))
    preds = {str(x["id"]): x for x in pred_rows}
    if len(preds) != len(pred_rows):
        raise ValueError("duplicate calibration predictions")
    counts, total_error, explained, matched_ids = Counter(), 0, 0, []
    explained_families = set()
    calibration_records = list(read_jsonl(dev_examples))
    if len({str(x["id"]) for x in calibration_records}) != len(calibration_records):
        raise ValueError("duplicate calibration IDs")
    for rec in calibration_records:
        pred = preds.get(str(rec["id"]))
        if not pred or pred.get("status") != "VALID" or pred.get("truncated"):
            continue
        if score_answer(pred["value"], rec["answer"]):
            continue
        total_error += 1
        matches = []
        for name, datum in mutation_outcomes(rec["program"]).items():
            if datum["different"] and score_answer(pred["value"], datum["outcome"]):
                matches.append(name)
        if matches:
            explained += 1
            explained_families.add(str(rec.get("family", "UNKNOWN_REPORT")))
            # Fractionally credit multiple plausible explanations.
            for name in matches:
                counts[name] += 1 / len(matches)
            matched_ids.append({"id": rec["id"], "mutations": matches})
    # Laplace smoothing documented; must NOT imply inferred mechanism is certain.
    raw = {name: 1.0 + counts[name] for name in MUTATIONS}
    s = sum(raw.values())
    result = {
        "hypothesis_weights": {k: v / s for k, v in raw.items()},
        "total_valid_wrong_predictions": total_error,
        "calibration_examples_sha256": sha256(dev_examples),
        "calibration_predictions_sha256": sha256(dev_predictions),
        "error_family_count": len(explained_families),
        "explained_error_families": sorted(explained_families),
        "mutation_compatibility_counts": dict(counts),
        "errors_explained_by_mutations": explained,
        "status": "OBSERVED_ERROR_SUPPORT" if explained >= min_explained and len(explained_families) >= min_error_families else "LOW_ERROR_SUPPORT",
        "warning": "Matching an answer to a mutant program is observational compatibility, not proof of an internal model hypothesis.",
        "matched": matched_ids,
    }
    write_json(out, result)
    return result


def score_example(example, weights):
    from math import log
    """Expected partition entropy of correct vs weighted mutant results.

    Note: program outputs are deterministic; this is a *diagnostic proxy* and is
    not proven to predict learning gains. Correct hypothesis gets prior mass 0.5.
    """
    gold = example["answer"]
    available = mutation_outcomes(example["program"])
    # GLOBAL fixed weight mass: inapplicable hypotheses predict the Gold outcome
    # for this input, rather than disappearing from the sample-specific prior.
    # This prevents longer programs from automatically receiving 0.5 wrong mass.
    total_weight = sum(weights.get(name, 0.0) for name in MUTATIONS)
    if total_weight <= 0:
        return {"score": 0.0, "supported_mutants": 0, "observable_partition": 1}
    prior = {name: 0.5 * weights.get(name, 0.0) / total_weight for name in MUTATIONS}
    groups = {rounded_bucket(gold): 0.5}
    eligible = {k: v for k, v in available.items() if v["different"]}
    for name in MUTATIONS:
        info = eligible.get(name)
        key = rounded_bucket(info["outcome"]) if info else rounded_bucket(gold)
        groups[key] = groups.get(key, 0.0) + prior[name]
    # Mutual information between hypothesis and deterministic outcome = H(outcome).
    entropy = -sum(p * log(p) for p in groups.values() if p > 0)
    return {"score": round(entropy, 10), "supported_mutants": len(eligible), "observable_partition": len(groups)}
