from hidepilot.io import write_jsonl, read_jsonl
from hidepilot.splits import filter_train_overlap


def test_family_overlap_is_removed(tmp_path):
    a = [{"id": "a", "family": "X"}, {"id": "b", "family": "Y"}]
    b = [{"id": "c", "family": "X"}]
    write_jsonl(tmp_path/"train.jsonl", a)
    write_jsonl(tmp_path/"dev.jsonl", b)
    r = filter_train_overlap(tmp_path/"train.jsonl", tmp_path/"dev.jsonl",
                             tmp_path/"filtered.jsonl", tmp_path/"report.json")
    assert r["train_remaining"] == 1
    assert list(read_jsonl(tmp_path/"filtered.jsonl"))[0]["id"] == "b"
