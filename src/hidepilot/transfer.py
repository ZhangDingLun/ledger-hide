"""Held-out observational compatibility audit; never a causal attribution."""
import json
import math
from pathlib import Path
from .hypotheses import MUTATIONS, mutation_outcomes
from .io import read_jsonl, sha256, write_json
from .numeric import score_answer


def audit_transfer(calibration, evaluation, predictions, weights_file, out):
    cal = list(read_jsonl(calibration))
    rows = list(read_jsonl(evaluation))
    pred_rows = list(read_jsonl(predictions))
    preds = {str(r['id']): r for r in pred_rows}
    ids = {str(r['id']) for r in rows}
    if not rows or len(ids) != len(rows) or len(preds) != len(pred_rows) or set(preds) != ids:
        raise ValueError('Held-out audit requires complete, unique, paired IDs')
    if {r['family'] for r in cal} & {r['family'] for r in rows} or {str(r['id']) for r in cal} & ids:
        raise ValueError('Calibration/evaluation overlap')
    fit = json.loads(Path(weights_file).read_text())
    if fit.get('calibration_examples_sha256') != sha256(calibration):
        raise ValueError('Calibration hash mismatch')
    weights = fit['hypothesis_weights']
    valid = wrong = explained = collision = 0
    log_gains = []
    families = set()
    for r in rows:
        p = preds[str(r['id'])]
        if p.get('status') != 'VALID' or p.get('truncated'):
            continue
        valid += 1
        if score_answer(p['value'], r['answer']):
            continue
        wrong += 1
        alternatives = mutation_outcomes(r['program'])
        eligible = {k for k, v in alternatives.items() if v['different']}
        compatible = {k for k in eligible if score_answer(p['value'], alternatives[k]['outcome'])}
        if not compatible:
            continue
        explained += 1
        collision += len(compatible) > 1
        families.add(r['family'])
        # Set-mass conditional on executable differing alternatives. Descriptive only.
        weighted_mass = sum(weights[k] for k in compatible) / sum(weights[k] for k in eligible)
        uniform_mass = len(compatible) / len(eligible)
        log_gains.append(math.log(weighted_mass / uniform_mass))
    result = {'evaluation_sha256': sha256(evaluation), 'calibration_sha256': sha256(calibration),
              'weights_sha256': sha256(weights_file), 'predictions_sha256': sha256(predictions),
              'examples': len(rows), 'valid_fraction': valid / len(rows), 'wrong': wrong,
              'compatible_errors': explained, 'ambiguous_matches': collision, 'error_families': len(families),
              'mean_conditional_log_mass_gain_vs_uniform': sum(log_gains)/len(log_gains) if log_gains else None,
              'status': 'DESCRIPTIVE_ONLY',
              'warning': 'Conditional on compatible wrong answers; excludes unexplained errors. Not a calibrated probability of internal reasoning or proof of training gain.'}
    write_json(out, result)
    return result
