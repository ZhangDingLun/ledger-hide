"""Safe *subset* of the FinQA executable DSL. No eval() or exec().

Unsupported operations are explicit rejects; they are NEVER silently converted.
"""
from dataclasses import dataclass
from decimal import Decimal, DivisionByZero, InvalidOperation, Overflow
import re
from .numeric import numeric_value, decimal_to_text

_STEP = re.compile(r"^([A-Za-z_][\w]*)\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)$")
REF = re.compile(r"^#(\d+)$")
SUPPORTED = {"add", "subtract", "multiply", "divide", "exp", "greater"}


@dataclass(frozen=True)
class Step:
    op: str
    left: str
    right: str

    def text(self):
        return f"{self.op}({self.left}, {self.right})"


def parse_program(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing program")
    chunks = [s.strip() for s in re.split(r"\s*\),\s*", text.strip())]
    steps = []
    for raw in chunks:
        if raw and not raw.endswith(")"):
            raw += ")"
        match = _STEP.fullmatch(raw)
        if match is None:
            raise ValueError(f"invalid step: {raw!r}")
        op = match.group(1).lower()
        if op not in SUPPORTED:
            raise ValueError(f"unsupported op {op}")
        step = Step(op, match.group(2).strip(), match.group(3).strip())
        # Fail fast on future/self-references and malformed operands.
        for operand in (step.left, step.right):
            m = REF.fullmatch(operand)
            if m:
                if int(m.group(1)) >= len(steps):
                    raise ValueError(f"forward reference {operand}")
            else:
                numeric_value(operand)
        steps.append(step)
    if not steps:
        raise ValueError("program has no steps")
    return steps


def program_text(steps):
    return ", ".join(s.text() for s in steps)


def _operand(text, computed):
    m = REF.fullmatch(text)
    return computed[int(m.group(1))] if m else numeric_value(text)


def execute(steps):
    values = []
    for step in steps:
        a = _operand(step.left, values)
        b = _operand(step.right, values)
        try:
            if step.op == "add":
                result = a + b
            elif step.op == "subtract":
                result = a - b
            elif step.op == "multiply":
                result = a * b
            elif step.op == "divide":
                if b == 0:
                    raise ValueError("division by zero")
                result = a / b
            elif step.op == "exp":
                if b != int(b) or abs(b) > 12 or abs(a) > 10**8:
                    raise ValueError("unsafe exponent")
                result = a ** int(b)
            elif step.op == "greater":
                result = Decimal(1 if a > b else 0)
            else:
                raise ValueError(f"unsupported op {step.op}")
        except (InvalidOperation, DivisionByZero, Overflow) as e:
            raise ValueError(f"execution failed: {e}") from e
        if not result.is_finite() or abs(result) > Decimal("1e30"):
            raise ValueError("nonfinite/huge program value")
        values.append(result)
    return values[-1], values


def validate_program(program, expected, abs_tol="0.02", rel_tol="0.001"):
    from .numeric import close_numeric
    steps = parse_program(program)
    outcome, _ = execute(steps)
    if not close_numeric(outcome, expected, Decimal(abs_tol), Decimal(rel_tol)):
        raise ValueError(f"official exe_ans {expected!r} != execution {decimal_to_text(outcome)}")
    return steps, outcome


def signature(steps):
    return "|".join(s.op for s in steps)
