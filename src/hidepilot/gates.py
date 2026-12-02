"""Gate A integrates evaluation, provenance, and direct LEDGER-G5 equivalence audits.

This is a *scientific admission*, not evidence that HIDE improves learning.
"""
import json
from pathlib import Path
from .io import read_jsonl, sha256, write_json


def gate_a(admission_file, selection_manifest_file, calibration_file, evaluation_file,
           training_file, out, overlap_threshold=0.95, transfer_file=None, review_file=None):
    admission = json.loads(Path(admission_file).read_text(encoding="utf-8"))
    selection = json.loads(Path(selection_manifest_file).read_text(encoding="utf-8"))
    cal = list(read_jsonl(calibration_file))
    ev = list(read_jsonl(evaluation_file))
    train = list(read_jsonl(training_file))
    reasons = []
    if admission.get("status") != "READY_FOR_MANUAL_TRAINING_DECISION":
        reasons.append("CALIBRATION_ADMISSION_BLOCKED")
    if admission.get("calibration_sha256") != sha256(calibration_file):
        reasons.append("CALIBRATION_SHA_MISMATCH")
    if admission.get("weights_sha256") != selection.get("weights_file_sha256"):
        reasons.append("SELECTION_WEIGHTS_SHA_MISMATCH")
    if selection.get("pool_sha256") != sha256(training_file):
        reasons.append("SELECTION_POOL_SHA_MISMATCH")
    if selection.get("selection_novelty_status") == "NO_DISTINCT_SELECTION_MECHANISM":
        reasons.append("HIDE_SELECTION_NEAR_EQUIVALENT_TO_SIMPLE_BASELINE")
    for name in ("g5_weakness", "g5_disagreement", "structural_hard", "model_hard", "random", "hide"):
        if name not in selection.get("arms", {}):
            reasons.append(f"MISSING_REQUIRED_ARM:{name}")
    for name in ("g5_weakness", "g5_disagreement", "structural_hard"):
        v = selection.get(f"hide_overlap_fraction_with_{name}")
        if v is None or v >= overlap_threshold:
            reasons.append(f"NOT_DISTINCT_FROM_{name.upper()}")
    family_sets = {
        "calibration": {r.get("family") for r in cal},
        "evaluation": {r.get("family") for r in ev},
        "train": {r.get("family") for r in train},
    }
    for a,b in (("calibration","evaluation"),("calibration","train"),("evaluation","train")):
        if family_sets[a] & family_sets[b]:
            reasons.append(f"REPORT_FAMILY_LEAK:{a}:{b}")
    id_sets = {name:{str(r["id"]) for r in rows} for name,rows in
               (("calibration",cal),("evaluation",ev),("train",train))}
    for a,b in (("calibration","evaluation"),("calibration","train"),("evaluation","train")):
        if id_sets[a] & id_sets[b]:
            reasons.append(f"ID_LEAK:{a}:{b}")
    if not cal or not ev or not train:
        reasons.append("EMPTY_SPLIT")
    if any(r.get("synthetic") or not r.get("official_program_verified") for r in cal+ev):
        reasons.append("NON_OFFICIAL_CAL_OR_EVAL_GOLD")
    if any(r.get("synthetic") for r in train):
        # Synthetic train data can be useful for the separate experiment, but
        # no traceable report family -> can't claim cross-report transfer.
        reasons.append("TRAIN_IS_SYNTHETIC_POOL_USE_SEPARATE_PROTOCOL")
    if any(not r.get("official_program_verified") for r in train):
        reasons.append("NON_OFFICIAL_TRAIN_GOLD")
    if any(not r.get("family") or r.get("family") == "UNKNOWN_REPORT" for r in cal+ev+train):
        reasons.append("UNKNOWN_REPORT_FAMILY")
    if any(len(rows) != len({str(r["id"]) for r in rows}) for rows in (cal, ev, train)):
        reasons.append("DUPLICATE_SPLIT_IDS")
    for name, meta in selection.get("arms", {}).items():
        arm_path = Path(selection_manifest_file).parent / f"{name}.jsonl"
        if not arm_path.is_file() or sha256(arm_path) != meta.get("sha256"):
            reasons.append(f"ARM_SHA_MISMATCH:{name}")
            continue
        arm_rows = list(read_jsonl(arm_path))
        by_id = {str(r["id"]): r for r in train}
        if len(arm_rows) != selection.get("budget_examples") or len({str(r["id"]) for r in arm_rows}) != len(arm_rows) or any(by_id.get(str(r["id"])) != r for r in arm_rows):
            reasons.append(f"ARM_NOT_EXACT_TRAIN_SUBSET:{name}")
    if not all(r.get("split") == "train" for r in train):
        reasons.append("TRAIN_SPLIT_INVALID")
    if admission.get("dev_examples") != len(cal):
        reasons.append("CALIBRATION_COUNT_NOT_MATCHED")
    # The pre-split full DEV is not the calibration input; verify the exact bytes.
    evidence = {"cal_sha256":sha256(calibration_file),"eval_sha256":sha256(evaluation_file),
                "train_sha256":sha256(training_file), "selection_file_sha256":sha256(selection_manifest_file),
                "admission_file_sha256":sha256(admission_file)}
    if not transfer_file or not Path(transfer_file).is_file():
        reasons.append("MISSING_HELDOUT_BEHAVIOR_AUDIT")
    else:
        transfer = json.loads(Path(transfer_file).read_text())
        evidence["transfer_file_sha256"] = sha256(transfer_file)
        if (transfer.get("evaluation_sha256") != evidence["eval_sha256"] or
            transfer.get("calibration_sha256") != evidence["cal_sha256"] or
            transfer.get("weights_sha256") != admission.get("weights_sha256")):
            reasons.append("HELDOUT_AUDIT_PROVENANCE_MISMATCH")
        if transfer.get("valid_fraction", 0) < 0.95 or transfer.get("error_families", 0) < 3:
            reasons.append("HELDOUT_BEHAVIOR_SUPPORT_INSUFFICIENT")
    if not review_file or not Path(review_file).is_file():
        reasons.append("MISSING_INDEPENDENT_SEMANTIC_AND_PROTOCOL_REVIEW")
    else:
        review = json.loads(Path(review_file).read_text())
        evidence["review_file_sha256"] = sha256(review_file)
        if (not review.get("reviewer") or not review.get("evidence_reference") or
            review.get("status") != "PASS" or
            any(review.get(k) != evidence.get(k) for k in ("cal_sha256", "eval_sha256", "train_sha256", "selection_file_sha256", "transfer_file_sha256"))):
            reasons.append("SEMANTIC_AND_PROTOCOL_REVIEW_NOT_BOUND_OR_NOT_PASSED")
    result = {"status": "GATE_A_GO_TO_MANUAL_LORA_DECISION" if not reasons else "GATE_A_STOP",
              "reasons": sorted(set(reasons)),
              "calibration_families":len(family_sets["calibration"]),
              "evaluation_families":len(family_sets["evaluation"]),
              "train_families":len(family_sets["train"]),
              "selection_overlaps":{name:selection.get(f"hide_overlap_fraction_with_{name}") for name in
                                    ("g5_weakness","g5_disagreement","structural_hard")},
              "source_hashes":evidence,
              "disclaimer":"Pass permits only manually reviewed minimal training. No claim of novelty or superiority."}
    write_json(out,result)
    return result
