import pytest
from decimal import Decimal
from hidepilot.numeric import numeric_value, close_numeric, decimal_to_text, score_answer

@pytest.mark.parametrize("s,x", [
    ("123", "123"), ("-12.5", "-12.5"), ("$1,234.50", "1234.50"),
    ("(1,200)", "-1200"), ("25%", "0.25"), ("const_m1", "-1"),
    ("const_100", "100"), ("+0.25", "0.25")])
def test_parse(s, x):
    assert numeric_value(s) == Decimal(x)

@pytest.mark.parametrize("s", ["Answer: <integer>", "12 or 13", "1 million", "2/3", "nan", "0x10", "2 USD more"])
def test_reject_ambiguous(s):
    with pytest.raises(ValueError):
        numeric_value(s)

def test_rounding():
    assert close_numeric("1.234", "1.23")
    assert decimal_to_text("0.0000") == "0"


def test_percentage_comparison():
    assert score_answer("25%", "0.25")
    assert not score_answer("25%", "25")
    assert not score_answer("0.30", "0.25")
