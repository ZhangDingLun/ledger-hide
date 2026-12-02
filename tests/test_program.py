import pytest
from hidepilot.program import parse_program, execute, validate_program, signature
from hidepilot.hypotheses import mutation_outcomes, score_example


def test_two_steps():
    steps = parse_program("subtract(120, 90), divide(#0, 90), multiply(#1, const_100)")
    value, trace = execute(steps)
    assert abs(float(value) - 33.3333333333) < 1e-8
    assert trace[0] == 30
    assert signature(steps) == "subtract|divide|multiply"


def test_forward_reference_rejected():
    with pytest.raises(ValueError):
        parse_program("subtract(#0, 5)")


def test_unsupported_operation_rejected():
    with pytest.raises(ValueError, match="unsupported"):
        parse_program("table_sum(10, 20)")


def test_zero_division():
    with pytest.raises(ValueError):
        execute(parse_program("divide(10, 0)"))


def test_negative_exponent():
    assert execute(parse_program("exp(2, const_m1)"))[0] == 0.5


def test_verify_official():
    assert validate_program("subtract(15, 12)", "3")[1] == 3
    with pytest.raises(ValueError, match="official exe_ans"):
        validate_program("subtract(15, 12)", "-3")


def test_mutation_distinguishes():
    variants = mutation_outcomes("subtract(90, 120)")
    assert variants["reverse_subtraction"]["outcome"] == "30"
    assert variants["reverse_subtraction"]["different"]
    score = score_example({"program": "subtract(90, 120)", "answer": "-30"},
                          {"reverse_subtraction": 1})
    assert score["score"] > 0
