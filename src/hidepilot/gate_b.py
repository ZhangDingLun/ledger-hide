"""Minimal multi-seed method gate on independent DEV evaluation; never publish GO by itself."""
from collections import defaultdict
import json
from pathlib import Path
from .io import read_jsonl, write_json, sha256
from .numeric import score_answer

REQUIRED = ("random", "structural_hard", "g5_disagreement", "g5_weakness", "model_hard", "hide")

def evaluate_manifest(manifest_file, out, min_seeds=3, min_gain=0.02):
    """Format:
    {"gold":".../dev_eval.jsonl","runs":[{"arm":"hide","seed":42,"pred":"..."}, ...]}
    Checks paired IDs, format, and real non-synthetic Gold. Aggregates by seed.
    """
    manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    gold_file = Path(manifest["gold"])
    gold = list(read_jsonl(gold_file))
    if not gold or any(r.get("synthetic") or not r.get("official_program_verified") for r in gold):
        raise ValueError("Gate B requires non-synthetic, verified independent evaluation gold")
    if len({str(r["id"]) for r in gold}) != len(gold):
        raise ValueError("duplicate Gold IDs")
    ids = {str(r["id"]) for r in gold}
    runs = defaultdict(dict)
    for row in manifest["runs"]:
        key = str(row["seed"])
        arm = row["arm"]
        if arm in runs[key]:
            raise ValueError(f"duplicate seed/arm: {key}/{arm}")
        preds_list = list(read_jsonl(row["pred"]))
        preds = {str(r["id"]):r for r in preds_list}
        if len(preds) != len(preds_list) or set(preds) != ids:
            raise ValueError(f"prediction IDs duplicate or unpaired: {row['pred']}")
        right = []
        for example in gold:
            p = preds[str(example["id"])]
            try:
                right.append(int(p.get("status") == "VALID" and score_answer(example["answer"],p["value"])))
            except (ValueError, TypeError):
                right.append(0)
        runs[key][arm] = {"accuracy": sum(right)/len(right), "correct":sum(right),
                          "file_sha256":sha256(row["pred"]),
                          "invalid":sum(p.get("status") != "VALID" for p in preds_list)}
    all_complete = all(set(REQUIRED).issubset(set(v)) for v in runs.values())
    deltas = {seed:{arm:arms["hide"]["accuracy"] - arms[arm]["accuracy"] for arm in REQUIRED if arm != "hide"}
              for seed, arms in runs.items() if set(REQUIRED).issubset(set(arms))}
    reasons = []
    if not all_complete:
        reasons.append("MISSING_REQUIRED_BASELINE_ARM")
    if len(deltas) < min_seeds:
        reasons.append("INSUFFICIENT_INDEPENDENT_SEEDS")
    if any(delta < min_gain for ds in deltas.values() for arm,delta in ds.items() if arm.startswith("g5_")):
        reasons.append("INSUFFICIENT_GAIN_OVER_G5")
    if any(delta <= 0 for ds in deltas.values() for delta in ds.values()):
        reasons.append("NOT_CONSISTENTLY_BETTER_THAN_ALL_BASELINES")
    status = "PROMISING_NEEDS_OOD_REPLICATION" if not reasons else "GATE_B_NOT_ADMITTED"
    result = {"status":status,"reasons":reasons,"gold_sha256":sha256(gold_file),
              "num_seeds":len(deltas),"num_gold_examples":len(gold),
              "per_seed":dict(runs),"hide_minus_baseline":deltas,
              "min_preregistered_gain":min_gain,
              "warning":"DEV-pilot evidence only; not a formal scientific significance test or permission for multi-round RSI. Requires independent OOD, fault reductions and matched total compute."}
    write_json(out,result)
    return result
