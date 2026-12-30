"""Command-line interface: ``phasing solve <problem.json>``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from typing import Sequence

from . import __version__
from .evaluate import summarise
from .model import ProblemError, load_problem
from .report import format_result
from .solver import solve


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="phasing",
        description="Investment sequencing optimizer for multi-phase development: choose when to "
        "deliver each infrastructure package and land parcel to maximise NPV under a "
        "per-period capital budget and precedence constraints.",
    )
    parser.add_argument("--version", action="version", version=f"phasing {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("solve", help="solve a sequencing problem and print the schedule")
    cmd.add_argument("problem", help="path to a problem JSON file")
    cmd.add_argument(
        "--method",
        choices=("exact", "heuristic", "auto"),
        default="auto",
        help="exact branch-and-bound, greedy + local search, or auto (exact for small problems)",
    )
    cmd.add_argument("--node-limit", type=int, default=2_000_000, help="search-node limit of the exact solver")
    cmd.add_argument("--csv", metavar="FILE", help="write the schedule table to FILE")
    cmd.add_argument("--json", metavar="FILE", help="write the full result to FILE as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        problem = load_problem(args.problem)
        result = solve(problem, method=args.method, node_limit=args.node_limit)
        summary = summarise(problem, result.schedule)
        print(format_result(problem, result, summary))
        if args.csv:
            with open(args.csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "name", "start", "finish", "cost", "npv_contribution"])
                for row in summary.rows:
                    writer.writerow([row[0], row[1], row[2], row[3], f"{row[4]:.4f}", f"{row[5]:.4f}"])
            print(f"\nSchedule written to {args.csv}")
        if args.json:
            payload = {
                "method": result.method,
                "npv": result.npv,
                "heuristic_npv": result.heuristic_npv,
                "exact_npv": result.exact_npv,
                "proven_optimal": result.proven_optimal,
                "gap": result.gap,
                "schedule": result.schedule,
                "not_built": summary.not_built,
                "capex": summary.capex.tolist(),
                "budget": summary.budget.tolist(),
                "cumulative_npv": summary.cumulative_npv.tolist(),
                "jobs": summary.jobs.tolist(),
                "readiness_ok": summary.readiness_ok,
            }
            with open(args.json, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            print(f"Result written to {args.json}")
    except ProblemError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
