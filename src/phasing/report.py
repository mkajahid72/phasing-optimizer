"""Plain-text formatting of a solved schedule for the command line."""

from __future__ import annotations

from .evaluate import ScheduleSummary, summarise
from .model import Problem
from .solver import SolveResult

__all__ = ["format_result"]


def _solver_lines(result: SolveResult) -> list[str]:
    lines = ["SOLVER"]
    lines.append(
        f"  Heuristic (greedy + local search)  NPV {result.heuristic_npv:>12,.2f}   "
        f"({result.heuristic_seconds:.2f} s)"
    )
    if result.exact_npv is not None:
        status = "proven optimal" if result.proven_optimal else "node limit reached, NOT proven optimal"
        lines.append(
            f"  Exact (branch-and-bound)           NPV {result.exact_npv:>12,.2f}   "
            f"({result.exact_seconds:.2f} s, {result.exact_nodes:,} nodes, {status})"
        )
        if result.gap is not None:
            lines.append(f"  Optimality gap of heuristic        {result.gap * 100:.2f}%")
        else:
            lines.append("  Optimality gap of heuristic        unknown (exact search did not finish)")
    else:
        lines.append("  Exact solver not run; the optimality gap is unknown")
    return lines


def format_result(problem: Problem, result: SolveResult, summary: ScheduleSummary | None = None) -> str:
    """Full text report: solver comparison, schedule, capex, NPV, jobs, readiness."""
    s = summary or summarise(problem, result.schedule)
    unit = f" ({problem.money_unit})" if problem.money_unit else ""
    label = problem.period_label
    lines = [f"Problem: {problem.name}"]
    if problem.note:
        lines.append(f"Note: {problem.note}")
    budget_rule = "unspent budget carries over" if problem.carry_over_unspent else "no carry-over of unspent budget"
    lines += [
        f"Horizon: {problem.horizon} {label}s | discount rate {problem.discount_rate * 100:.2f}% | "
        f"{problem.n} components | {budget_rule}"
        + (f" | benefits counted {problem.benefit_tail_periods} {label}s beyond the horizon"
           if problem.benefit_tail_periods else ""),
        "",
    ]
    lines += _solver_lines(result)

    width = max([len("Component")] + [len(r[1]) for r in s.rows]) + 2
    lines += ["", f"SCHEDULE{unit}",
              f"  {'Component':<{width}}{'Start':>6}{'Finish':>8}{'Cost':>10}{'NPV contrib.':>14}",
              "  " + "-" * (width + 38)]
    for _cid, name, start, finish, cost, contrib in s.rows:
        lines.append(f"  {name:<{width}}{start:>6}{finish:>8}{cost:>10,.1f}{contrib:>14,.2f}")
    lines.append("  " + "-" * (width + 38))
    lines.append(f"  {'Total':<{width}}{'':>6}{'':>8}{sum(r[4] for r in s.rows):>10,.1f}{s.npv:>14,.2f}")
    if s.not_built:
        names = [problem.components[problem.index[c]].name for c in s.not_built]
        lines.append(f"  Not built within the horizon: {', '.join(names)}")
    else:
        lines.append("  All components are built within the horizon.")

    lines += ["", f"BY {label.upper()}{unit}",
              f"  {label.capitalize():<8}{'Capex':>10}{'Budget':>10}{'Used':>8}{'Benefit':>10}"
              f"{'Cum. NPV':>12}{'Jobs':>10}",
              "  " + "-" * 68]
    for t in range(problem.horizon):
        used = f"{s.capex[t] / s.budget[t] * 100:.0f}%" if s.budget[t] > 0 else "-"
        lines.append(
            f"  {t + 1:<8}{s.capex[t]:>10,.1f}{s.budget[t]:>10,.1f}{used:>8}{s.benefit[t]:>10,.1f}"
            f"{s.cumulative_npv[t]:>12,.2f}{s.jobs[t]:>10,.0f}"
        )
    if problem.benefit_tail_periods:
        lines.append(f"  {'beyond':<8}{'':>10}{'':>10}{'':>8}{'':>10}{s.npv:>12,.2f}"
                     f"   (adds {s.tail_npv:,.2f} of discounted post-horizon benefit)")
    lines.append(f"  Total NPV: {s.npv:,.2f}")

    lines += ["", "INFRASTRUCTURE-READINESS CHECK"]
    if not s.readiness:
        lines.append("  No scheduled component has prerequisites.")
    for check in s.readiness:
        name = problem.components[problem.index[check.component]].name
        status = "OK" if check.ok else "VIOLATION"
        start = check.benefit_from - problem.components[problem.index[check.component]].duration
        lines.append(
            f"  {status:<10}{name}: prerequisites in service from {label} "
            f"{check.prerequisites_ready_from}, construction starts {label} {start}, "
            f"benefit from {label} {check.benefit_from}"
        )
    if s.violations:
        lines.append("  CONSTRAINT VIOLATIONS:")
        lines += [f"    - {v}" for v in s.violations]
    else:
        lines.append("  Budget and precedence constraints: all satisfied.")
    return "\n".join(lines)
