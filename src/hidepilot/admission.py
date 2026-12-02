"""Pre-registered feasibility gate, never claims scientific method superiority."""
import json
from pathlib import Path
from .io import read_jsonl, write_json, sha256


def admission(dev_gold, dev_predictions, weights_file, out, min_valid=0.95,
              min_explained=15, min_real_families=3):
    gold = list(read_jsonl(dev_gold))
    prediction_rows = list(read_jsonl(dev_predictions))
    preds = {str(p["id"]): p for p in prediction_rows}
    ids = [str(r["id"]) for r in gold]
    weights = json.loads(Path(weights_file).read_text(encoding="utf-8"))
    valid = [r for r in gold if str(r["id"]) in preds and preds[str(r["id"])].get("status") == "VALID" and not preds[str(r["id"])].get("truncated")]
    fraction = len(valid) / len(gold) if gold else 0
    families = len({r.get("family") for r in valid})
    synthetic = any(r.get("synthetic", False) for r in gold)
    trace_consistent = (weights.get("calibration_examples_sha256") == sha256(dev_gold)
                        and weights.get("calibration_predictions_sha256") == sha256(dev_predictions))
    errors_supported_families = weights.get("error_family_count", 0)
    reasons = []
    if len(ids) != len(set(ids)) or len(preds) != len(prediction_rows) or set(preds) != set(ids):
        reasons.append("CALIBRATION_IDS_NOT_EXACTLY_PAIRED")
    if any(not r.get("official_program_verified") for r in gold):
        reasons.append("NON_OFFICIAL_CALIBRATION_GOLD")
    if not trace_consistent:
        reasons.append("HYPOTHESIS_CALIBRATION_PROVENANCE_MISMATCH")
    if errors_supported_families < min_real_families:
        reasons.append("INSUFFICIENT_INDEPENDENT_ERROR_FAMILIES")
    if synthetic:
        reasons.append("SYNTHETIC_DEMO_NOT_RESEARCH")
    if fraction < min_valid:
        reasons.append("FORMAT_PROTOCOL_BLOCKED")
    if weights.get("errors_explained_by_mutations", 0) < min_explained:
        reasons.append("INSUFFICIENT_EXPLAINED_ERRORS")
    if families < min_real_families:
        reasons.append("INSUFFICIENT_INDEPENDENT_FAMILIES")
    status = "READY_FOR_MANUAL_TRAINING_DECISION" if not reasons else "BLOCKED"
    result = {"status": status, "reasons": reasons, "dev_examples": len(gold),
              "calibration_sha256": sha256(dev_gold), "predictions_sha256": sha256(dev_predictions),
              "weights_sha256": sha256(weights_file), "min_explained": min_explained,
              "valid_output_count": len(valid), "valid_fraction": fraction,
              "independent_dev_families": families,
              "error_supported_families": errors_supported_families,
              "explainable_errors": weights.get("errors_explained_by_mutations"),
              "warning": "Engineering/evidence gate only. GO for publication requires held-out, cost-matched multi-seed training."}
    write_json(out, result)
    return result
