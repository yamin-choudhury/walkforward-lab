"""Command-line entry point: ``walkforward-lab demo`` and ``walkforward-lab check-causal``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from walkforward_lab.causality import builtin_checks
from walkforward_lab.experiment import LabConfig
from walkforward_lab.report import causal_report, demo_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="walkforward-lab",
        description="Leakage-aware validation and backtest statistics on synthetic data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="print the deterministic demo report")
    demo.add_argument("--seed", type=int, default=LabConfig().seed, help="data seed")
    causal = sub.add_parser("check-causal", help="run the future-independence harness")
    causal.add_argument("--n", type=int, default=2000, help="series length")
    causal.add_argument("--cuts", type=int, default=25, help="number of random cuts")
    causal.add_argument("--seed", type=int, default=0, help="data and cut seed")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        sys.stdout.write(demo_report(LabConfig(seed=args.seed)))
        return 0
    results = builtin_checks(n=args.n, n_cuts=args.cuts, seed=args.seed)
    sys.stdout.write(causal_report(results, args.n, args.cuts))
    return 0 if all(r.as_expected for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
