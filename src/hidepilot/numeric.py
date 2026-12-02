"""Conservative financial numeric normalization; percent is a proportion (25%->0.25)."""
from decimal import Decimal, InvalidOperation
import re

# Never silently take the last number from a model's unfinished reasoning.
_ATOM = re.compile(r"^[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")


def numeric_value(value):
    """Parse strict numeric / percentage / accounting negative / FinQA constants.

    '25%' -> Decimal('0.25') (fraction, following FinQA program semantics).
    No magnitude guessing for 'million', which requires a source-specific scale.
    """
    if isinstance(value, bool) or value is None:
        raise ValueError(f"not numeric: {value!r}")
    if isinstance(value, Decimal):
        result = value
    else:
        text = str(value).strip().replace("−", "-").replace("–", "-")
        text = text.strip()
        if text.startswith("const_"):
            text = text[6:]
            if text.startswith("m"):
                text = "-" + text[1:]
        neg = text.startswith("(") and text.endswith(")")
        if neg:
            text = text[1:-1].strip()
        text = text.replace("$", "").replace("€", "").replace("£", "").strip()
        percent = text.endswith("%")
        if percent:
            text = text[:-1].strip()
        text = re.sub(r"\s*(USD|EUR|GBP)\s*$", "", text, flags=re.I).strip()
        if not _ATOM.fullmatch(text):
            raise ValueError(f"unsupported numeric value {value!r}")
        try:
            result = Decimal(text.replace(",", ""))
        except InvalidOperation as e:
            raise ValueError(f"invalid Decimal {value!r}") from e
        if neg:
            result = -result
        if percent:
            result = result / Decimal(100)
    if not result.is_finite():
        raise ValueError("nonfinite value")
    return result


def close_numeric(a, b, abs_tol=Decimal("0.02"), rel_tol=Decimal("0.001")):
    av, bv = numeric_value(a), numeric_value(b)
    return abs(av - bv) <= max(abs_tol, rel_tol * max(abs(av), abs(bv)))


def decimal_to_text(value):
    d = numeric_value(value)
    if d == 0:
        return "0"
    return format(d.normalize(), "f")


def rounded_bucket(value, decimals=4):
    return str(round(numeric_value(value), decimals))


def score_answer(prediction, gold, relative_tol=Decimal("0.01"), abs_tol=Decimal("0.00001")):
    """Direct-number *proxy*: 1% relative tolerance, not FinQA official Program ExecAcc.

    Percent signs are normalized into fractions. Near zero uses a tiny absolute
    floor, not the old loose program-import tolerance.
    """
    a, b = numeric_value(prediction), numeric_value(gold)
    return abs(a - b) <= max(abs_tol, abs(b) * relative_tol)
