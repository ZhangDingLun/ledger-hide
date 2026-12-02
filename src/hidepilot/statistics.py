"""Clustered pair-wise accuracy and bootstrap with frozen group units."""
import random
from collections import defaultdict
from .io import read_jsonl, write_json
from .numeric import score_answer


def _right(rec, pred):
    if pred is None or pred.get("status") != "VALID":
        return False
    try:
        return score_answer(rec["answer"], pred["value"])
    except (ValueError, KeyError):
        return False


def compare_predictions(gold_path, a_path, b_path, out_path, cluster="family", resamples=2000, seed=17):
    gold = list(read_jsonl(gold_path))
    aa = list(read_jsonl(a_path))
    bb = list(read_jsonl(b_path))
    a = {str(x["id"]): x for x in aa}
    b = {str(x["id"]): x for x in bb}
    if len(a) != len(aa) or len(b) != len(bb):
        raise ValueError("duplicate predictions")
    if not gold:
        raise ValueError("empty gold")
    if resamples < 100:
        # Support smoke tests with small resamples while rejecting zero.
        if resamples < 1:
            raise ValueError("resamples must be positive")
    if len({str(r["id"]) for r in gold}) != len(gold):
        raise ValueError("duplicate gold IDs")
    groups = defaultdict(list)
    for row in gold:
        if str(row["id"]) not in a or str(row["id"]) not in b:
            raise ValueError(f"missing paired output for {row['id']}")
        groups[str(row.get(cluster, row["id"]))].append(row)
    clusters = list(groups)
    def measure(selected_clusters):
        rows = [r for g in selected_clusters for r in groups[g]]
        av = sum(_right(r, a[r["id"]]) for r in rows) / len(rows)
        bv = sum(_right(r, b[r["id"]]) for r in rows) / len(rows)
        return av, bv, bv-av
    a_acc, b_acc, delta = measure(clusters)
    rng = random.Random(seed)
    sims = sorted(measure([rng.choice(clusters) for _ in clusters])[2] for _ in range(resamples))
    lo = sims[int(0.025 * len(sims))]
    hi = sims[min(len(sims)-1, int(0.975 * len(sims)))]
    outcome = {"a_accuracy": a_acc, "b_accuracy": b_acc, "delta_b_minus_a": delta,
               "bootstrap_95pct_ci": [lo, hi], "clusters": len(clusters), "samples": len(gold),
               "invalid_a": sum(a[r["id"]].get("status") != "VALID" for r in gold),
               "invalid_b": sum(b[r["id"]].get("status") != "VALID" for r in gold),
               "warning": "Direct-answer numeric 1% proxy is NOT official FinQA Program ExecAcc. Cluster bootstrap descriptive; no blind-test tuning."}
    write_json(out_path, outcome)
    return outcome
