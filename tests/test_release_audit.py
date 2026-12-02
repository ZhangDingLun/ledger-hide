import json
import pytest
from hidepilot.demo import build_demo
from hidepilot.io import read_jsonl, write_jsonl
from hidepilot.hypotheses import fit_hypotheses
from hidepilot.admission import admission
from hidepilot.splits import split_calibration
from hidepilot.transfer import audit_transfer


def test_duplicate_prediction_blocked(tmp_path):
    build_demo(tmp_path)
    d, p, w = [tmp_path / f for f in ('dev.jsonl','dev_predictions.jsonl','weights.json')]
    fit_hypotheses(d,p,w)
    rows = list(read_jsonl(p))
    write_jsonl(p, rows + rows[:1])
    out = admission(d,p,w,tmp_path/'admission.json')
    assert 'CALIBRATION_IDS_NOT_EXACTLY_PAIRED' in out['reasons']
    with pytest.raises(ValueError, match='duplicate calibration'):
        fit_hypotheses(d,p,w)


def test_transfer_family_disjoint_and_bound(tmp_path):
    build_demo(tmp_path)
    split_calibration(tmp_path/'dev.jsonl',tmp_path/'split')
    cal, ev = [tmp_path/'split'/f for f in ('dev_cal.jsonl','dev_eval.jsonl')]
    ids = {r['id'] for r in read_jsonl(cal)}
    preds = list(read_jsonl(tmp_path/'dev_predictions.jsonl'))
    cp, ep = tmp_path/'calp.jsonl', tmp_path/'evp.jsonl'
    write_jsonl(cp,[r for r in preds if r['id'] in ids]); write_jsonl(ep,[r for r in preds if r['id'] not in ids])
    w=tmp_path/'weights.json'
    fit_hypotheses(cal,cp,w)
    result=audit_transfer(cal,ev,ep,w,tmp_path/'transfer.json')
    assert result['valid_fraction']==1 and result['compatible_errors']>0
    with pytest.raises(ValueError,match='overlap'):
        audit_transfer(cal,cal,cp,w,tmp_path/'bad.json')
