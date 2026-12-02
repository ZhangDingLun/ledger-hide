import pytest
from hidepilot.protocol import parse_final

@pytest.mark.parametrize("s,val", [("FINAL_ANSWER: -25%", "-0.25"),
                                    ("FINAL_ANSWER: 1,245.25 USD", "1245.25"),
                                    ("FINAL_ANSWER: 0", "0")])
def test_valid(s, val):
    assert parse_final(s) == {"status": "VALID", "value": val}

@pytest.mark.parametrize("s", ["Answer: <integer>", "FINAL_ANSWER: <integer>",
                                   "Think 90-120 = -30\nFINAL_ANSWER: -30",
                                   "FINAL_ANSWER: 12 or 13", "FINAL_ANSWER: 123 million",
                                   "12", "Step 2:"])
def test_invalid(s):
    assert parse_final(s)["status"] != "VALID"

def test_truncation_priority():
    assert parse_final("FINAL_ANSWER: 5", truncated=True)["status"] == "TRUNCATED"


def test_percentage_gold_completion():
    from hidepilot.protocol import gold_completion
    assert gold_completion({"answer": "0.25", "is_percentage": True}) == "FINAL_ANSWER: 25%"
