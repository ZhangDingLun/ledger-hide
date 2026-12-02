"""Command-line entrance. Stdlib CPU commands do not import HF or torch."""
import argparse
import json


def make_parser():
    p = argparse.ArgumentParser(prog="hidepilot", description="HIDE scientific pilot (fail-closed by default)")
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="CPU synthetic fixture; NOT research data")
    demo.add_argument("--out", required=True)

    synth = sub.add_parser("generate-pool", help="Create synthetic executable financial ledger QA candidate pool")
    synth.add_argument("--out", required=True)
    synth.add_argument("--per-template", type=int, default=30)
    synth.add_argument("--seed", type=int, default=42)

    prep = sub.add_parser("prepare-finqa", help="Import ORIGINAL FinQA JSON only")
    prep.add_argument("--finqa-dir", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--splits", nargs="+", choices=["train", "dev", "test"], default=["train", "dev"])

    split = sub.add_parser("split-calibration", help="Report-family-disjoint calibration/evaluation split of FinQA DEV")
    split.add_argument("--dev", required=True)
    split.add_argument("--out", required=True)
    split.add_argument("--calibration-fraction", type=float, default=0.5)
    split.add_argument("--seed", type=int, default=42)

    leakage = sub.add_parser("filter-overlap", help="Remove train examples that share a report family with DEV")
    leakage.add_argument("--train", required=True)
    leakage.add_argument("--dev", required=True)
    leakage.add_argument("--out", required=True)
    leakage.add_argument("--report", required=True)

    fit = sub.add_parser("fit-hypotheses")
    fit.add_argument("--dev", required=True)
    fit.add_argument("--pred", required=True)
    fit.add_argument("--out", required=True)
    fit.add_argument("--min-explained", type=int, default=15)

    select = sub.add_parser("select")
    select.add_argument("--pool", required=True)
    select.add_argument("--weights", required=True)
    select.add_argument("--out", required=True)
    select.add_argument("--budget", type=int, required=True)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--baseline-pred")
    select.add_argument("--max-context-chars", type=int, default=4000)

    inf = sub.add_parser("infer", help="Frozen local HF inference, no auto download")
    inf.add_argument("--examples", required=True)
    inf.add_argument("--out", required=True)
    inf.add_argument("--model", required=True)
    inf.add_argument("--adapter")
    inf.add_argument("--allow-gpu", action="store_true")
    inf.add_argument("--allow-hub-download", action="store_true")
    inf.add_argument("--min-free-gib", type=float, default=12)
    inf.add_argument("--max-gpu-util", type=int, default=20)
    inf.add_argument("--max-new-tokens", type=int, default=96)
    inf.add_argument("--max-input-tokens", type=int, default=3072)
    inf.add_argument("--limit", type=int, default=0)

    tok = sub.add_parser("token-audit", help="CPU tokenize arms, gate training fairness")
    tok.add_argument("--arms", nargs="+", required=True)
    tok.add_argument("--model", required=True)
    tok.add_argument("--out", required=True)
    tok.add_argument("--max-length", type=int, default=2048)
    tok.add_argument("--tolerance", type=float, default=0.05)
    tok.add_argument("--steps", type=int, default=30)
    tok.add_argument("--seed", type=int, default=42)
    tok.add_argument("--allow-hub-download", action="store_true")

    tr = sub.add_parser("train-lora", help="Explicit opt-in, only one adapter per run")
    tr.add_argument("--examples", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--token-report", required=True)
    tr.add_argument("--admission", required=True)
    tr.add_argument("--gate-a", required=True)
    tr.add_argument("--arm", required=True)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--steps", type=int, default=30)
    tr.add_argument("--learning-rate", type=float, default=1e-4)
    tr.add_argument("--max-length", type=int, default=2048)
    tr.add_argument("--rank", type=int, default=8)
    tr.add_argument("--allow-training", action="store_true")
    tr.add_argument("--allow-gpu", action="store_true")
    tr.add_argument("--allow-hub-download", action="store_true")
    tr.add_argument("--min-free-gib", type=float, default=12)
    tr.add_argument("--max-gpu-util", type=int, default=20)

    comp = sub.add_parser("compare")
    comp.add_argument("--gold", required=True)
    comp.add_argument("--pred-a", required=True)
    comp.add_argument("--pred-b", required=True)
    comp.add_argument("--out", required=True)
    comp.add_argument("--cluster", default="family")
    comp.add_argument("--resamples", type=int, default=2000)
    comp.add_argument("--seed", type=int, default=17)

    ad = sub.add_parser("admission")
    ad.add_argument("--dev", required=True)
    ad.add_argument("--pred", required=True)
    ad.add_argument("--weights", required=True)
    ad.add_argument("--out", required=True)
    gate = sub.add_parser("gate-a", help="Research GO/STOP; checks calibrated hypotheses, G5 baselines, leakage")
    gate.add_argument("--admission", required=True)
    gate.add_argument("--selection", required=True)
    gate.add_argument("--calibration", required=True)
    gate.add_argument("--evaluation", required=True)
    gate.add_argument("--train", required=True)
    gate.add_argument("--out", required=True)
    gate.add_argument("--transfer")
    gate.add_argument("--review")
    gate.add_argument("--overlap-threshold", type=float, default=0.95)
    transfer = sub.add_parser("audit-transfer", help="Independent report-family compatibility audit")
    for key in ("calibration", "evaluation", "predictions", "weights", "out"):
        transfer.add_argument("--" + key, required=True)
    gb = sub.add_parser("gate-b", help="Check multi-seed performance vs G5 and hard baselines")
    gb.add_argument("--manifest", required=True)
    gb.add_argument("--out", required=True)
    gb.add_argument("--min-seeds", type=int, default=3)
    gb.add_argument("--min-gain", type=float, default=0.02)
    return p


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.command == "demo":
        from .demo import build_demo
        result = build_demo(args.out)
    elif args.command == "generate-pool":
        from .synthesis import generate_pool
        result = generate_pool(args.out, args.per_template, args.seed)
    elif args.command == "prepare-finqa":
        from .finqa import prepare_finqa
        result = prepare_finqa(args.finqa_dir, args.out, args.splits)
    elif args.command == "split-calibration":
        from .splits import split_calibration
        result = split_calibration(args.dev, args.out, args.calibration_fraction, args.seed)
    elif args.command == "filter-overlap":
        from .splits import filter_train_overlap
        result = filter_train_overlap(args.train, args.dev, args.out, args.report)
    elif args.command == "fit-hypotheses":
        from .hypotheses import fit_hypotheses
        result = fit_hypotheses(args.dev, args.pred, args.out, args.min_explained)
    elif args.command == "select":
        from .selection import select_pool
        result = select_pool(args.pool, args.weights, args.out, args.budget, args.seed,
                             args.baseline_pred, args.max_context_chars)
    elif args.command == "infer":
        from .inference import infer
        result = infer(args.examples, args.out, args.model, args.allow_gpu,
                       args.allow_hub_download, args.adapter, args.min_free_gib,
                       args.max_gpu_util, args.max_new_tokens, args.max_input_tokens, args.limit)
    elif args.command == "token-audit":
        from .token_budget import audit_tokens
        result = audit_tokens(args.arms, args.model, args.out, args.max_length,
                              args.tolerance, args.allow_hub_download, args.steps, args.seed)
    elif args.command == "train-lora":
        from .training import train_lora
        result = train_lora(args.examples, args.out, args.model, args.token_report,
                            args.admission, args.arm, args.seed, args.steps, args.learning_rate, args.max_length,
                            args.rank, args.allow_gpu, args.allow_training,
                            args.allow_hub_download, args.min_free_gib, args.max_gpu_util, args.gate_a)
    elif args.command == "compare":
        from .statistics import compare_predictions
        result = compare_predictions(args.gold, args.pred_a, args.pred_b, args.out,
                                     args.cluster, args.resamples, args.seed)
    elif args.command == "admission":
        from .admission import admission
        result = admission(args.dev, args.pred, args.weights, args.out)
    elif args.command == "audit-transfer":
        from .transfer import audit_transfer
        result = audit_transfer(args.calibration, args.evaluation, args.predictions, args.weights, args.out)
    elif args.command == "gate-b":
        from .gate_b import evaluate_manifest
        result = evaluate_manifest(args.manifest, args.out, args.min_seeds, args.min_gain)
    elif args.command == "gate-a":
        from .gates import gate_a
        result = gate_a(args.admission, args.selection, args.calibration, args.evaluation,
                        args.train, args.out, args.overlap_threshold, args.transfer, args.review)
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
