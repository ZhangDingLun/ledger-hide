"""Blind-source leakage controls. Never claim report-disjoint without this check."""
from .io import read_jsonl, write_jsonl, write_json


def filter_train_overlap(train_file, dev_file, train_out, out_report):
    train = list(read_jsonl(train_file))
    dev = list(read_jsonl(dev_file))
    dev_families = {r.get("family") for r in dev}
    dev_ids = {r["id"] for r in dev}
    keep = [r for r in train if r.get("family") not in dev_families and r["id"] not in dev_ids]
    removed = [r for r in train if r.get("family") in dev_families or r["id"] in dev_ids]
    if not keep:
        raise RuntimeError("No independent train families after filtering; use another split, do not ignore overlap")
    write_jsonl(train_out, keep)
    report = {"original_train": len(train), "dev_count": len(dev), "train_remaining": len(keep),
              "train_removed": len(removed), "overlapping_families": sorted({r["family"] for r in removed}),
              "warning": "Disjoint by report family only. Does not guarantee disjoint program templates or companies."}
    write_json(out_report, report)
    return report


def split_calibration(dev_file, out_dir, calibration_fraction=0.5, seed=42):
    """Deterministically split official DEV into disjoint report-family calibration/evaluation.

    No test data are read. This is a fixed split and not a claim of company/template OOD.
    """
    import hashlib
    from pathlib import Path
    from .io import sha256
    if not 0.1 <= calibration_fraction <= 0.9:
        raise ValueError("calibration_fraction must be within [0.1,0.9]")
    rows = list(read_jsonl(dev_file))
    families = {str(row.get("family") or "UNKNOWN_REPORT") for row in rows}
    if "UNKNOWN_REPORT" in families or len(families) < 2:
        raise RuntimeError("Need >=2 real report families, with known provenance, for calibration/evaluation split")
    if any(r.get("split") != "dev" for r in rows):
        raise RuntimeError("Only official DEV records may be divided for pilot evaluation")
    if len({str(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs in DEV")
    ordered = sorted(families, key=lambda family: hashlib.sha256(f"{seed}|{family}".encode()).hexdigest())
    n_cal = min(len(ordered)-1, max(1, round(len(ordered)*calibration_fraction)))
    cal_families = set(ordered[:n_cal])
    calibration = [row for row in rows if row["family"] in cal_families]
    evaluation = [row for row in rows if row["family"] not in cal_families]
    output = Path(out_dir)
    write_jsonl(output / "dev_cal.jsonl", calibration)
    write_jsonl(output / "dev_eval.jsonl", evaluation)
    report = {"source_sha256": sha256(dev_file), "seed": seed, "requested_calibration_fraction": calibration_fraction,
              "cal_count": len(calibration), "eval_count": len(evaluation),
              "cal_families": len(cal_families), "eval_families": len(families-cal_families),
              "calibration_sha256": sha256(output / "dev_cal.jsonl"),
              "evaluation_sha256": sha256(output / "dev_eval.jsonl"),
              "report_family_overlap": 0,
              "warning": "Diagnostic development split only; not fully independent company/program-template OOD."}
    write_json(output / "dev_split_manifest.json", report)
    return report
