import pytest
from hidepilot.program import parse_program, execute
from hidepilot.protocol import parse_final
from hidepilot.numeric import numeric_value


def test_no_python_expression_execution():
    with pytest.raises(ValueError):
        parse_program("__import__('os').system('echo hi')")


def test_out_of_range():
    with pytest.raises(ValueError):
        execute(parse_program("exp(99, 99)"))


def test_malformed_numeric():
    with pytest.raises(ValueError):
        numeric_value("1,2,3")


def test_bad_placeholder():
    assert parse_final("FINAL_ANSWER: {number}")["status"] == "PLACEHOLDER"
