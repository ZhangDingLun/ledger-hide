"""Synthetic fixture generation for CPU integration tests ONLY.

Demo data/predictions must never be treated as real model performance or FinQA.
"""
from pathlib import Path
from .io import write_jsonl, write_json
from .program import parse_program, execute
from .numeric import decimal_to_text
from .hypotheses import mutation_outcomes


def build_demo(outdir):
    base = Path(outdir)
    base.mkdir(parents=True, exist_ok=True)
    training, dev, predictions = [], [], []
    recipes = [
        ("subtract", "subtract({a}, {b})", "What was the absolute change from the previous value to the current value?"),
        ("ratio", "divide({a}, {b})", "What was the ratio of the current value to the previous value?"),
        ("sum", "add({a}, {b})", "What is the combined total of these two values?"),
        ("product", "multiply({a}, {b})", "What is the product of the two reported quantities?"),
        ("pct", "subtract({a}, {b}), divide(#0, {b}), multiply(#1, const_100)", "What is the percentage change from previous to current?"),
    ]
    for i in range(40):
        recipe, pattern, question = recipes[i % len(recipes)]
        a, b = 43 + i * 3, 6 + (i % 17)
        program = pattern.format(a=a, b=b)
        steps = parse_program(program)
        outcome, _ = execute(steps)
        record = {"id": f"DEMO_{i:04d}", "source": "SYNTHETIC_DEMO_NOT_FINQA",
                  "split": "train" if i < 30 else "dev", "family": f"DEMO_FAMILY_{i // 2}",
                  "program_family": recipe, "context": f"Synthetic company ledger: current = {a}; previous = {b}.",
                  "question": question, "program": program, "answer": decimal_to_text(outcome),
                  "synthetic": True, "official_program_verified": False}
        if i < 30:
            training.append(record)
        else:
            dev.append(record)
            mutants = mutation_outcomes(program)
            eligible = [x for x in mutants.values() if x["different"]]
            if eligible:
                predictions.append({"id": record["id"], "value": eligible[0]["outcome"],
                                    "status": "VALID", "raw": "SYNTHETIC DEMO WRONG ANSWER"})
            else:
                predictions.append({"id": record["id"], "value": record["answer"],
                                    "status": "VALID", "raw": "SYNTHETIC DEMO CORRECT ANSWER"})
    write_jsonl(base / "train.jsonl", training)
    write_jsonl(base / "dev.jsonl", dev)
    write_jsonl(base / "dev_predictions.jsonl", predictions)
    write_json(base / "DEMO_ONLY.json", {"WARNING": "Synthetic examples and fabricated mutant outputs for software integration, never scientific model data", "train": len(training), "dev": len(dev)})
    return {"train": len(training), "dev": len(dev), "out": str(base)}
