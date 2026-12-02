import json
from pathlib import Path
import pytest
from hidepilot.demo import build_demo
from hidepilot.hypotheses import fit_hypotheses
from hidepilot.selection import select_pool
from hidepilot.splits import split_calibration
from hidepilot.admission import admission
from hidepilot.gates import gate_a
from hidepilot.gate_b import evaluate_manifest
from hidepilot.io import read_jsonl, write_json, write_jsonl


def test_calibration_eval_split_disjoint_and_repeatable(tmp_path):
    build_demo(tmp_path)
    x=split_calibration(tmp_path/'dev.jsonl', tmp_path/'s1', 0.5, 42)
    y=split_calibration(tmp_path/'dev.jsonl', tmp_path/'s2', 0.5, 42)
    assert x['report_family_overlap']==0
    assert x['calibration_sha256']==y['calibration_sha256']
    cal=list(read_jsonl(tmp_path/'s1/dev_cal.jsonl'))
    ev=list(read_jsonl(tmp_path/'s1/dev_eval.jsonl'))
    assert len(cal)+len(ev)==10
    assert not ({r['family'] for r in cal}&{r['family'] for r in ev})


def test_selection_includes_g5_direct_baselines(tmp_path):
    build_demo(tmp_path)
    fit_hypotheses(tmp_path/'dev.jsonl',tmp_path/'dev_predictions.jsonl',tmp_path/'weights.json')
    result=select_pool(tmp_path/'train.jsonl',tmp_path/'weights.json',tmp_path/'arms',6)
    assert {'random','structural_hard','g5_disagreement','g5_weakness','hide'} <= set(result['arms'])
    assert 'hide_overlap_fraction_with_g5_weakness' in result
    assert 'g5_baseline_definition' in result


def test_calibration_provenance_tamper_blocks(tmp_path):
    build_demo(tmp_path)
    fit_hypotheses(tmp_path/'dev.jsonl',tmp_path/'dev_predictions.jsonl',tmp_path/'weights.json')
    xs=list(read_jsonl(tmp_path/'dev_predictions.jsonl'))
    xs[0]['raw']='tampered'
    write_jsonl(tmp_path/'dev_predictions.jsonl',xs)
    r=admission(tmp_path/'dev.jsonl',tmp_path/'dev_predictions.jsonl',tmp_path/'weights.json',tmp_path/'admission.json')
    assert 'HYPOTHESIS_CALIBRATION_PROVENANCE_MISMATCH' in r['reasons']


def test_gate_a_synthetic_and_pool_hash_fail_closed(tmp_path):
    build_demo(tmp_path)
    fit_hypotheses(tmp_path/'dev.jsonl',tmp_path/'dev_predictions.jsonl',tmp_path/'weights.json')
    select_pool(tmp_path/'train.jsonl',tmp_path/'weights.json',tmp_path/'arms',5)
    admission(tmp_path/'dev.jsonl',tmp_path/'dev_predictions.jsonl',tmp_path/'weights.json',tmp_path/'admission.json')
    split_calibration(tmp_path/'dev.jsonl',tmp_path/'split')
    r=gate_a(tmp_path/'admission.json',tmp_path/'arms/selection_manifest.json',
             tmp_path/'split/dev_cal.jsonl',tmp_path/'split/dev_eval.jsonl',
             tmp_path/'train.jsonl',tmp_path/'gate_a.json')
    assert r['status']=='GATE_A_STOP'
    assert any('NON_OFFICIAL' in x or 'SYNTHETIC' in x for x in r['reasons'])


def test_gate_b_paired_predictions_and_3_seeds(tmp_path):
    gold=[]
    for i in range(40):
        gold.append({'id':f'i{i}', 'family':f'f{i//4}', 'answer':'5',
                    'official_program_verified':True, 'synthetic':False})
    write_jsonl(tmp_path/'eval.jsonl',gold)
    runs=[]
    for seed in (42,43,44):
        for arm in ('random','structural_hard','g5_disagreement','g5_weakness','model_hard','hide'):
            preds=[{'id':f'i{i}','status':'VALID','value': ('5' if arm=='hide' or i%4 else '4')}
                   for i in range(40)]
            file=tmp_path/f'{seed}_{arm}.jsonl'
            write_jsonl(file,preds)
            runs.append({'seed':seed,'arm':arm,'pred':str(file)})
    write_json(tmp_path/'manifest.json',{'gold':str(tmp_path/'eval.jsonl'),'runs':runs})
    good=evaluate_manifest(tmp_path/'manifest.json',tmp_path/'res.json')
    assert good['status']=='PROMISING_NEEDS_OOD_REPLICATION'
    with pytest.raises(ValueError,match='duplicate seed/arm'):
        write_json(tmp_path/'manifest.json',{'gold':str(tmp_path/'eval.jsonl'),'runs':runs+[runs[0]]})
        evaluate_manifest(tmp_path/'manifest.json',tmp_path/'res.json')
