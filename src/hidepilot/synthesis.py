"""Explicitly synthetic financial-ledger QA; NO alteration of real financial disclosures.

The template generator yields an executable pool. It does NOT by itself prove
self-improvement. HIDE chooses from this pool using wrong-program diagnostics.
"""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import random
from .program import parse_program, execute, signature
from .numeric import decimal_to_text
from .io import write_jsonl, write_json

# All quantities below are FICTIONAL amounts in millions of USD unless noted.
# Prompts define each computation unambiguously; no reliance on contested accounting definitions.
TEMPLATES = {
    "revenue_absolute_change": (
        "Revenue FY2024: {b} million USD. Revenue FY2025: {a} million USD.",
        "How many million USD did revenue change from FY2024 to FY2025?",
        "subtract({a}, {b})"),
    "revenue_percent_change": (
        "Revenue FY2024: {b} million USD. Revenue FY2025: {a} million USD.",
        "What was revenue percentage change from FY2024 to FY2025, using FY2024 as the base?",
        "subtract({a}, {b}), divide(#0, {b})"),
    "current_previous_ratio": (
        "Synthetic ledger, value FY2024: {b}, value FY2025: {a}.",
        "What is the ratio of the FY2025 value divided by FY2024 value?",
        "divide({a}, {b})"),
    "gross_profit": (
        "Fictional revenue: {a} million USD. Fictional cost of goods sold: {b} million USD.",
        "What is gross profit in million USD (revenue minus cost)?",
        "subtract({a}, {b})"),
    "combined_regional_revenue": (
        "Fictional domestic revenue: {a} million USD. International revenue: {b} million USD.",
        "What is total revenue in million USD (sum of domestic and international)?",
        "add({a}, {b})"),
    "operating_margin": (
        "Fictional operating profit: {b} million USD. Revenue: {a} million USD.",
        "What is operating margin in percentage points (operating profit divided by revenue times 100)?",
        "divide({b}, {a})"),
    "net_assets": (
        "Fictional total assets: {a} million USD; total liabilities: {b} million USD.",
        "What is total equity in million USD (assets minus liabilities)?",
        "subtract({a}, {b})"),
    "total_funding": (
        "Fictional equity: {a} million USD; liabilities: {b} million USD.",
        "What is their combined funding in million USD?",
        "add({a}, {b})"),
    "remaining_allowance": (
        "Fictional approved annual allowance: {a} million USD; spent so far: {b} million USD.",
        "What allowance remains in million USD (approved minus spent)?",
        "subtract({a}, {b})"),
    "share_of_total": (
        "Fictional product category revenue: {b} million USD; total revenue: {a} million USD.",
        "What percentage of the total revenue came from the product category?",
        "divide({b}, {a})"),
}


def generate_pool(out, per_template=30, seed=42):
    if per_template <= 0:
        raise ValueError("per_template must be positive")
    rng = random.Random(seed)
    rows, failures = [], Counter()
    for name, (ctx, question, pattern) in TEMPLATES.items():
        for i in range(per_template):
            a = rng.randrange(30, 1500)
            b = rng.randrange(5, 300)
            if b == a:
                b += 1
            program = pattern.format(a=a, b=b)
            try:
                steps = parse_program(program)
                answer, _ = execute(steps)
                record = {
                    "id": f"SYN_{name}_{i:05d}", "split": "train", "source": "SYNTHETIC_LEDGER",
                    "family": f"SYN_TEMPLATE_{name}", "program_family": signature(steps),
                    "question": question, "context": ctx.format(a=a, b=b),
                    "program": program, "answer": decimal_to_text(answer),
                    "is_percentage": name in {"revenue_percent_change", "operating_margin", "share_of_total"},
                    "synthetic": True, "official_program_verified": False,
                    "synthetic_program_verified": True,
                    "synthetic_counterfactual_disclosure": "Fictional ledger. Not a real company disclosure.",
                }
                rows.append(record)
            except (ValueError, ArithmeticError) as e:
                failures[str(e)] += 1
    write_jsonl(out, rows)
    report = {"seed": seed, "per_template": per_template, "templates": list(TEMPLATES),
              "accepted": len(rows), "rejected": sum(failures.values()), "rejection_reasons": dict(failures),
              "warning": "SYNTHETIC TRAINING POOL; template family count is not independent real-report count. Test on official unmodified FinQA."}
    write_json(str(out) + ".manifest.json", report)
    return report
