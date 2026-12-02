"""Strict final-answer extraction: never harvest numbers from incomplete CoT."""
import re
from .numeric import numeric_value, decimal_to_text

_FINAL = re.compile(r"^FINAL_ANSWER:\s*(.+?)\s*$", re.I)
_FORMAT_VALUE = re.compile(r"^[\s$€£()+\-\d.,eE%]+(?:\s*(?:USD|EUR|GBP))?$", re.I)

SYSTEM = "You are a financial arithmetic assistant. Compute carefully. Output exactly one line: FINAL_ANSWER: followed by the actual numeric result. No placeholders, no explanation."


def user_prompt(example):
    return f"Evidence (table and text):\n{example['context']}\n\nQuestion: {example['question']}\n\nReturn one line that begins FINAL_ANSWER: followed by the computed result. For percentages use the % sign. Never echo a placeholder."


def parse_final(text, truncated=False):
    if truncated:
        return {"status": "TRUNCATED", "value": None}
    if not isinstance(text, str) or not text.strip():
        return {"status": "EMPTY", "value": None}
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != 1:
        return {"status": "FORMAT_INVALID", "value": None}
    m = _FINAL.fullmatch(lines[0])
    if not m:
        return {"status": "FORMAT_INVALID", "value": None}
    raw = m.group(1).strip()
    if re.search(r"<[^>]+>|\{[^{}]+\}|\b(?:integer|number|answer|value)\b", raw, re.I):
        return {"status": "PLACEHOLDER", "value": None}
    if not _FORMAT_VALUE.fullmatch(raw):
        return {"status": "FORMAT_INVALID", "value": None}
    try:
        val = decimal_to_text(numeric_value(raw))
    except ValueError:
        return {"status": "FORMAT_INVALID", "value": None}
    return {"status": "VALID", "value": val}


def gold_completion(example):
    """Write the same answer information under a consistent percent convention."""
    from decimal import Decimal
    value = numeric_value(example["answer"])
    if example.get("is_percentage", False):
        return f"FINAL_ANSWER: {decimal_to_text(value * Decimal(100))}%"
    return f"FINAL_ANSWER: {decimal_to_text(value)}"
