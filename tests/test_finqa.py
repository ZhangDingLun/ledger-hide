import json
import pytest
from hidepilot.finqa import convert_item, prepare_finqa
from hidepilot.io import read_jsonl


def sample(i=0, program="subtract(120, 90)", answer="30"):
    return {"id": f"COMPANY/2023/page_2.pdf-{i}", "filename": "COMPANY/2023/page_2.pdf",
            "pre_text": ["2023 report excerpt."],
            "table": [["Year", "Revenue"], ["2022", "90"], ["2023", "120"]],
            "post_text": [], "qa": {"question": "What is the difference?", "program": program,
                                      "exe_ans": answer, "answer": answer}}


def test_convert():
    r = convert_item(sample(), "train")
    assert r["answer"] == "30"
    assert r["family"] == "COMPANY/2023"
    assert "2023 | 120" in r["context"]


def test_missing_gold_rejects():
    s = sample()
    del s["qa"]["exe_ans"]
    with pytest.raises(ValueError):
        convert_item(s, "train")


def test_prepare_keeps_rejection_reasons(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    json.dump([sample(), sample(1, "table_sum(1, 2)", "3")],
              (data / "train.json").open("w"))
    json.dump([sample(2)], (data / "dev.json").open("w"))
    manifest = prepare_finqa(data, tmp_path / "out")
    assert manifest["splits"]["train"]["accepted"] == 1
    assert manifest["splits"]["train"]["rejected"] == 1
    assert len(list(read_jsonl(tmp_path / "out" / "train.jsonl"))) == 1
