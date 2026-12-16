"""Command line interface.

Exit codes: 0 = emit / checks pass, 2 = abstain / check failed
(usable as a CI gate), 1 = usage or input error.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import DEFAULT_SWEEP_ALPHAS, Gate, calibrate, load_records, sweep_alphas
from .demo import main as demo_main


def _print(payload, as_json):
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="conformal-gate", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run the simulated-judge demo")
    p.add_argument("--json", action="store_true", help="print the simulated demo metrics as JSON")
    p.add_argument("--alpha", type=float, default=0.1, help="target miscoverage (default: %(default)s)")
    p.add_argument("--seed", type=int, default=7, help="calibration seed (held-out uses seed + 1)")
    p.add_argument("--n", type=int, default=400, help="records per simulated split (default: %(default)s)")

    p = sub.add_parser("calibrate", help="build a gate from labelled records (JSONL/JSON/CSV)")
    p.add_argument("input", help="JSONL/JSON/CSV calibration records")
    p.add_argument("--alpha", type=float, default=0.1, help="target miscoverage (default 0.1)")
    p.add_argument(
        "--class-conditional",
        action="store_true",
        help="Mondrian calibration: separate threshold per label (probs mode only); "
        "coverage then holds per label, at the cost of smaller per-label n",
    )
    p.add_argument("--weighted", action="store_true", help="opt in to marginal covariate-shift calibration")
    p.add_argument("--out", required=True, help="where to write the gate JSON")

    p = sub.add_parser(
        "decide",
        help="emit or abstain on one record, or a batch file (exit 0 emit, 2 abstain)",
    )
    p.add_argument("--gate", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--score", type=float, help="P(answer is correct), score mode")
    group.add_argument("--probs", help='JSON object of label -> probability, probs mode')
    group.add_argument(
        "--input",
        help="JSONL/JSON/CSV records file (or - for stdin): one JSON decision "
        "per line on stdout, emit/abstain summary on stderr, exit 0 if every "
        "record emits, 2 if any abstains",
    )
    p.add_argument("--weight", type=float, help="test-point likelihood ratio for single weighted decision")
    p.add_argument("--json", action="store_true", help="single-record mode only; batch output is always JSONL")

    p = sub.add_parser("evaluate", help="empirical coverage / emit / selective error on labelled records")
    p.add_argument("--gate", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--min-coverage", type=float, help="exit 2 if empirical coverage is below this")
    p.add_argument(
        "--min-per-label-coverage",
        type=float,
        help="exit 2 naming every label whose empirical coverage is below this "
        "(marginal coverage can hide an under-covered label)",
    )
    p.add_argument("--max-selective-error", type=float, help="exit 2 if selective error exceeds this or no records emit")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("check-shift", help="warn if live scores drifted from calibration (exit 2 on warning)")
    p.add_argument("--gate", required=True)
    p.add_argument("--input", required=True, help="JSONL/JSON/CSV unlabelled live records")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("sweep", help="risk/coverage curve over alpha, for choosing alpha")
    p.add_argument("--calibration", required=True, help="JSONL/JSON/CSV labelled calibration records")
    p.add_argument("--input", help="held-out labelled records (default: calibration set, flagged in-sample)")
    p.add_argument("--alphas", help="comma-separated alphas (default 0.01,0.02,0.05,0.1,0.15,0.2,0.3)")
    p.add_argument(
        "--class-conditional",
        action="store_true",
        help="sweep Mondrian (per-label) gates instead of marginal ones (probs mode only)",
    )
    p.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return demo_main(as_json=args.json, alpha=args.alpha, seed=args.seed, n=args.n)
        if args.command == "calibrate":
            gate = calibrate(
                load_records(args.input), alpha=args.alpha, class_conditional=args.class_conditional, weighted=args.weighted
            )
            gate.save(args.out)
            payload = gate.to_dict()
            payload["calibration_stats_in_sample"] = payload.pop("calibration_stats")
            _print(payload, as_json=True)
            return 0
        if args.command == "sweep":
            alphas = [float(a) for a in args.alphas.split(",")] if args.alphas else None
            rows = sweep_alphas(
                load_records(args.calibration),
                load_records(args.input) if args.input else None,
                alphas=alphas if alphas is not None else DEFAULT_SWEEP_ALPHAS,
                class_conditional=args.class_conditional,
            )
            if args.json:
                print(json.dumps(rows, indent=2, sort_keys=True))
            else:
                if rows and rows[0]["in_sample"]:
                    print("warning: no --input given; rows are in-sample and overstate coverage", file=sys.stderr)
                print("alpha  tau     coverage  emit   selective_err  marginal_err")
                for row in rows:
                    tau = "  -   " if row["tau"] is None else f"{row['tau']:.3f} "
                    selective = "  -   " if row["selective_error"] is None else f"{row['selective_error']:.3f} "
                    print(
                        f"{row['alpha']:<6} {tau}  {row['coverage']:.3f}     {row['emit_rate']:.3f}  "
                        f"{selective}        {row['marginal_emitted_error']:.3f}"
                    )
            return 0
        gate = Gate.load(args.gate)
        if args.command == "decide":
            if args.weight is not None and (args.input is not None or not gate.weighted):
                raise ValueError("--weight requires a weighted gate and single-record input")
            if args.input is not None:
                records = load_records(args.input)
                if not records:
                    raise ValueError(f"no records in {args.input}")
                # Decide everything before printing: an input error must
                # not leave partial JSONL on stdout for a pipe to consume.
                decisions = [gate.decide_record(record) for record in records]
                for decision in decisions:
                    print(json.dumps(decision, sort_keys=True))
                # One-line summary on stderr: stdout stays pure JSONL
                # for pipes, but a human in a terminal or CI log should
                # not have to count lines to learn how many abstained.
                emitted = sum(1 for d in decisions if d["decision"] == "emit")
                print(
                    f"decide: {len(decisions)} records, {emitted} emit, "
                    f"{len(decisions) - emitted} abstain",
                    file=sys.stderr,
                )
                return 0 if emitted == len(decisions) else 2
            record = {"score": args.score} if args.score is not None else {"probs": json.loads(args.probs)}
            if args.weight is not None:
                record["weight"] = args.weight
            decision = gate.decide_record(record)
            _print(decision, args.json)
            return 0 if decision["decision"] == "emit" else 2
        if args.command == "evaluate":
            stats = gate.evaluate(load_records(args.input))
            _print(stats, args.json)
            # Report every failed gate, not just the first: a CI log
            # that names all the problems saves a fix-rerun cycle.
            failures = []
            if args.min_coverage is not None and stats["coverage"] < args.min_coverage:
                failures.append(f"coverage {stats['coverage']} < {args.min_coverage}")
            if args.min_per_label_coverage is not None:
                for label, bucket in stats["per_label"].items():
                    if bucket["coverage"] < args.min_per_label_coverage:
                        failures.append(
                            f"label {label!r} coverage {bucket['coverage']} "
                            f"< {args.min_per_label_coverage} (n={bucket['n']})"
                        )
            if args.max_selective_error is not None:
                if stats["selective_error"] is None:
                    failures.append(
                        f"selective_error undefined (0 emitted of {stats['n']})"
                    )
                elif stats["selective_error"] > args.max_selective_error:
                    failures.append(
                        f"selective_error {stats['selective_error']} > {args.max_selective_error}"
                    )
            for failure in failures:
                print(f"FAIL: {failure}", file=sys.stderr)
            return 2 if failures else 0
        if args.command == "check-shift":
            result = gate.check_shift(load_records(args.input))
            _print(result, args.json)
            return 2 if result["warning"] else 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
