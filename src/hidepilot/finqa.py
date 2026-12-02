"""FinQA official-JSON importer; we do not redistribute or relabel FinQA."""
from collections import Counter
from pathlib import Path
import json
import re
from .program import validate_program, signature, program_text
from .numeric import decimal_to_text
from .io import write_jsonl, write_json, sha256


def _render_context(item):
    parts = []
    for s in item.get("pre_text", []) or []:
        if isinstance(s, str) and s.strip():
            parts.append(s.strip())
    table = item.get("table", []) or []
    if table:
        parts.append("Table:")
        for row in table:
            if isinstance(row, list):
                parts.append(" | ".join(str(cell) for cell in row))
    for s in item.get("post_text", []) or []:
        if isinstance(s, str) and s.strip():
            parts.append(s.strip())
    return "\n".join(parts)


def _report_family(item):
    name = str(item.get("filename", "") or item.get("id", "")).strip()
    # Keep report identity when available; for missing IDs explicitly use unknown.
    if not name:
        return "UNKNOWN_REPORT"
    m = re.match(r"^(.+?)/page_\d+(?:\.pdf)?(?:[-/].*)?$", name)
    return m.group(1) if m else name.split("-page_")[0]


def convert_item(item, split):
    qa = item.get("qa") or {}
    question, source_program = qa.get("question", ""), qa.get("program", "")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("missing question")
    if qa.get("exe_ans") is None:
        raise ValueError("missing official executable answer")
    steps, value = validate_program(source_program, qa["exe_ans"])
    context = _render_context(item)
    if not context:
        raise ValueError("missing evidence")
    doc_id = str(item.get("id", "") or item.get("filename", ""))
    if not doc_id:
        raise ValueError("missing sample id")
    return {
        "id": doc_id,
        "source": "FinQA_original_official_json",
        "split": split,
        "family": _report_family(item),
        "program_family": signature(steps),
        "question": question,
        "context": context,
        "program": program_text(steps),
        "answer": decimal_to_text(value),
        "original_exe_ans": str(qa["exe_ans"]),
        "is_percentage": "%" in str(qa.get("answer", "")) or "%" in str(qa.get("exe_ans", "")),
        "synthetic": False,
        "official_program_verified": True,
    }


def prepare_finqa(finqa_dir, out, splits=("train", "dev")):
    """Use official original JSON splits. Never auto-touch blind test unless explicit."""
    basedir = Path(finqa_dir)
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {"source": str(basedir.resolve()), "splits": {}}
    seen = set()
    for split in splits:
        if split not in ("train", "dev", "test"):
            raise ValueError(f"bad FinQA split {split}")
        filename = basedir / f"{split}.json"
        if not filename.is_file():
            raise FileNotFoundError(f"Official FinQA split not found: {filename}")
        raw = json.loads(filename.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("FinQA file must contain a JSON list")
        accepted, rejected = [], Counter()
        for idx, item in enumerate(raw):
            try:
                r = convert_item(item, split)
                if r["id"] in seen:
                    raise ValueError("duplicate ID across splits")
                seen.add(r["id"])
                accepted.append(r)
            except (ValueError, TypeError, KeyError, ArithmeticError) as e:
                rejected[str(e)[:100]] += 1
        write_jsonl(outdir / f"{split}.jsonl", accepted)
        manifest["splits"][split] = {
            "total": len(raw), "accepted": len(accepted), "rejected": sum(rejected.values()),
            "rejection_reasons": dict(rejected.most_common(30)),
            "source_sha256": sha256(filename), "output_sha256": sha256(outdir / f"{split}.jsonl"),
            "report_families": len({r["family"] for r in accepted}),
            "program_families": len({r["program_family"] for r in accepted}),
        }
        if not accepted:
            raise RuntimeError(f"No verified FinQA records in {split}; inspect rejection reasons")
    write_json(outdir / "import_manifest.json", manifest)
    return manifest
