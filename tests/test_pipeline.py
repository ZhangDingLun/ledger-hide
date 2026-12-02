import json
import pytest
from hidepilot.demo import build_demo
from hidepilot.hypotheses import fit_hypotheses
from hidepilot.selection import select_pool
from hidepilot.admission import admission
from hidepilot.hf_runtime import gpu_preflight, check_model_reference
from hidepilot.io import read_jsonl
from hidepilot.statistics import compare_predictions


def test_end_to_end_demo(tmp_path):
    build_demo(tmp_path)
    fitted = fit_hypotheses(tmp_path / "dev.jsonl", tmp_path / "dev_predictions.jsonl", tmp_path / "weights.json")
    assert fitted["status"] == "OBSERVED_ERROR_SUPPORT"
    sel = select_pool(tmp_path / "train.jsonl", tmp_path / "weights.json", tmp_path / "arms", 5)
    assert len(sel["arms"]) == 5
    assert all(v["count"] == 5 for v in sel["arms"].values())
    dec = admission(tmp_path / "dev.jsonl", tmp_path / "dev_predictions.jsonl", tmp_path / "weights.json", tmp_path / "admission.json")
    assert dec["status"] == "BLOCKED"
    assert "SYNTHETIC_DEMO_NOT_RESEARCH" in dec["reasons"]


def test_gpu_gated():
    with pytest.raises(RuntimeError, match="--allow-gpu"):
        gpu_preflight(False)
    with pytest.raises(RuntimeError, match="LOCAL DIRECTORY"):
        check_model_reference("some/nonexistent-model", False)


def test_hypothesis_insufficient_is_blocked(tmp_path):
    build_demo(tmp_path)
    weights = fit_hypotheses(tmp_path / "dev.jsonl", tmp_path / "dev_predictions.jsonl", tmp_path / "weights.json", min_explained=100)
    assert weights["status"] == "LOW_ERROR_SUPPORT"
    with pytest.raises(ValueError, match="not admitted"):
        select_pool(tmp_path / "train.jsonl", tmp_path / "weights.json", tmp_path / "arms", 5)


def test_compare_identical_predictions(tmp_path):
    build_demo(tmp_path)
    result = compare_predictions(tmp_path / "dev.jsonl", tmp_path / "dev_predictions.jsonl",
                                 tmp_path / "dev_predictions.jsonl", tmp_path / "compare.json", resamples=25)
    assert result["delta_b_minus_a"] == 0
    assert result["clusters"] == 5


def test_model_hard_requires_real_coverage(tmp_path):
    from hidepilot.io import write_jsonl
    build_demo(tmp_path)
    fit_hypotheses(tmp_path / "dev.jsonl", tmp_path / "dev_predictions.jsonl", tmp_path / "weights.json")
    write_jsonl(tmp_path / "partial.jsonl", [{"id": "DEMO_0000", "value": "3", "status": "VALID"}])
    with pytest.raises(ValueError, match="requires >=95%"):
        select_pool(tmp_path / "train.jsonl", tmp_path / "weights.json",
                    tmp_path / "arms", 5, base_predictions=tmp_path / "partial.jsonl")


def test_train_requires_explicit_authorization(tmp_path):
    from hidepilot.training import train_lora
    with pytest.raises(RuntimeError, match="BOTH"):
        train_lora("missing", tmp_path / "out", "model", "token.json", "admission.json", "hide")
