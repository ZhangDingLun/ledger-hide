"""Selection ablations: same candidate pool, metadata, train label availability."""
import json
import random
from pathlib import Path
from .hypotheses import score_example, mutation_outcomes
from .io import read_jsonl, write_jsonl, write_json, sha256
from .numeric import score_answer, rounded_bucket
from .program import parse_program


def _difficulty(rec, pred=None):
    if pred and pred.get("status") == "VALID":
        try:
            return (0 if score_answer(pred["value"], rec["answer"]) else 1,
                    len(parse_program(rec["program"])))
        except ValueError:
            pass
    return (0, len(parse_program(rec["program"])))


def select_pool(pool, weights_file, out_dir, budget, seed=42, base_predictions=None,
                max_chars=4000, allowed_families=None):
    """No blind-test samples. Generates 4 arms using exactly SAME candidate pool.

    Each arm has equal sample COUNT. Exact token matching is enforced separately
    by `token-audit`; if it fails, do not train.
    """
    if budget < 1:
        raise ValueError("budget must be positive")
    info = json.loads(Path(weights_file).read_text(encoding="utf-8"))
    weights = info["hypothesis_weights"]
    if info.get("status") != "OBSERVED_ERROR_SUPPORT":
        raise ValueError("HIDE not admitted: too few identifiable DEV errors. Do not replace with uniform hidden fallback.")
    examples = list(read_jsonl(pool))
    if any(e.get("split") != "train" for e in examples):
        raise ValueError("Selection pool must contain only training split")
    if allowed_families is not None:
        examples = [x for x in examples if x["family"] in allowed_families]
    examples = [e for e in examples if len(e["context"]) <= max_chars]
    ids = [str(r["id"]) for r in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source ID in candidate pool")
    if budget > len(examples):
        raise ValueError(f"budget {budget} exceeds candidate pool {len(examples)}")
    pred_rows = list(read_jsonl(base_predictions)) if base_predictions else []
    preds = {str(p["id"]): p for p in pred_rows}
    if len(preds) != len(pred_rows):
        raise ValueError("duplicate model-hard predictions")
    if base_predictions:
        valid_predicted = sum(preds.get(str(e["id"]), {}).get("status") == "VALID" for e in examples)
        if valid_predicted / len(examples) < 0.95:
            raise ValueError("Real model_hard baseline requires >=95% VALID predictions on the same candidate pool")
    rng = random.Random(seed)
    perm = rng.sample(examples, k=len(examples))
    index = {x["id"]: i for i, x in enumerate(perm)}
    scores = {e["id"]: score_example(e, weights)["score"] for e in examples}
    # G5 operational approximations: original LEDGER is a research plan, not a public implementation.
    # G5 disagreement counts unique executable answer buckets, without behavioral weights.
    # G5 weakness selects by calibrated erroneous-rule category applicability, ignoring output partitions.
    g5_disagreement, g5_weakness = {}, {}
    for e in examples:
        mutations = mutation_outcomes(e["program"])
        distinct = {rounded_bucket(e["answer"])}
        for m in mutations.values():
            distinct.add(rounded_bucket(m["outcome"]))
        g5_disagreement[e["id"]] = len(distinct)
        g5_weakness[e["id"]] = sum(weights.get(m, 0.0) for m in mutations)
    if len({round(v, 5) for v in scores.values()}) < 2:
        raise ValueError("HIDE score flat across candidate pool; stop rather than picking arbitrary samples")
    # Length-stratification controls the trivial 'more/larger text = higher HIDE' explanation.
    # It also makes the actual tokenizer audit less likely to fail, without replacing it.
    n_bins = min(4, len(examples), budget)
    ordered = sorted(examples, key=lambda e: (len(e["question"])+len(e["context"]), index[e["id"]]))
    bins = [[] for _ in range(n_bins)]
    for j, e in enumerate(ordered):
        bins[min(n_bins - 1, j * n_bins // len(ordered))].append(e)
    exact = [budget * len(g) / len(ordered) for g in bins]
    quotas = [int(x) for x in exact]
    missing = budget - sum(quotas)
    for j in sorted(range(n_bins), key=lambda k: (-(exact[k] - quotas[k]), k))[:missing]:
        quotas[j] += 1
    assert sum(quotas) == budget and all(q <= len(g) for q, g in zip(quotas, bins))

    def stratified(rank_fn):
        selected = []
        for group, quota in zip(bins, quotas):
            ranked = sorted(group, key=rank_fn)
            selected.extend(ranked[:quota])
        return selected

    arms = {
        "random": stratified(lambda x: index[x["id"]]),
        "structural_hard": stratified(lambda x: (-_difficulty(x)[1], index[x["id"]])),
        "model_hard": stratified(lambda x: (-_difficulty(x, preds.get(str(x["id"])))[0],
                                                    -_difficulty(x)[1], index[x["id"]])) if preds else None,
        "g5_disagreement": stratified(lambda x: (-g5_disagreement[x["id"]], index[x["id"]])),
        "g5_weakness": stratified(lambda x: (-g5_weakness[x["id"]], index[x["id"]])),
        "hide": stratified(lambda x: (-scores[x["id"]], index[x["id"]])),
    }
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"pool_sha256": sha256(pool), "weights_file_sha256": sha256(weights_file),
                "seed": seed, "budget_examples": budget, "pool_examples": len(examples),
                "score_min": min(scores.values()), "score_max": max(scores.values()),
                "length_stratification_bins": n_bins, "length_stratification_quotas": quotas,
        "g5_baseline_definition": {
            "g5_disagreement": "Distinct gold/mutant result buckets, no behavior weights",
            "g5_weakness": "Sum of calibrated error-category mass applicable to task, no answer partitions",
            "disclaimer": "Operational LEDGER G5 proxies; not a reproduction of a published implementation"
        },
                "arms": {}, "baseline_predictions": str(base_predictions) if base_predictions else None, "baseline_predictions_sha256": sha256(base_predictions) if base_predictions else None, "readme": "Sample-count matched ONLY. Run token-audit and obtain PASS before LoRA."}
    # Selection overlap is a scientific falsification signal, not an error in CI.
    for other in ("structural_hard", "model_hard", "g5_disagreement", "g5_weakness", "random"):
        if arms.get(other) is not None:
            a = {r["id"] for r in arms["hide"]}
            b = {r["id"] for r in arms[other]}
            manifest[f"hide_overlap_fraction_with_{other}"] = len(a & b) / budget
            manifest[f"hide_jaccard_with_{other}"] = len(a & b) / len(a | b)
    manifest["selection_novelty_status"] = (
        "NO_DISTINCT_SELECTION_MECHANISM"
        if any(manifest.get(f"hide_overlap_fraction_with_{name}", 0) >= 0.95
               for name in ("structural_hard", "model_hard", "g5_disagreement", "g5_weakness"))
        else "SELECTION_DIFFERS_BUT_TRAINING_GAIN_UNVERIFIED"
    )
    for arm, selected in arms.items():
        if selected is None:
            continue
        output = target / f"{arm}.jsonl"
        write_jsonl(output, selected)
        manifest["arms"][arm] = {
            "sha256": sha256(output), "count": len(selected),
            "mean_hide_score": sum(scores[r["id"]] for r in selected) / len(selected),
            "report_families": len({r["family"] for r in selected}),
        }
    write_json(target / "selection_manifest.json", manifest)
    return manifest
