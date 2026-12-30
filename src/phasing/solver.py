"""Front end that runs the heuristic and/or exact solver and compares them."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .evaluate import schedule_npv, violations
from .exact import solve_exact
from .heuristic import solve_heuristic
from .model import Problem, ProblemError

__all__ = ["SolveResult", "solve", "AUTO_EXACT_MAX_COMPONENTS"]

#: ``method="auto"`` uses the exact solver up to this many components.
AUTO_EXACT_MAX_COMPONENTS = 14


@dataclass
class SolveResult:
    """Result of :func:`solve`.

    ``schedule`` is the best feasible schedule found.  ``gap`` is
    ``(exact NPV - heuristic NPV) / |exact NPV|`` and is only reported when
    the exact solver proved optimality.
    """

    method: str
    schedule: dict[str, int]
    npv: float
    heuristic_schedule: dict[str, int]
    heuristic_npv: float
    heuristic_seconds: float
    exact_npv: float | None = None
    exact_seconds: float | None = None
    exact_nodes: int | None = None
    proven_optimal: bool = False
    gap: float | None = None


def solve(problem: Problem, method: str = "auto", node_limit: int = 2_000_000) -> SolveResult:
    """Solve ``problem`` with ``method`` = ``"exact"``, ``"heuristic"`` or ``"auto"``.

    The heuristic always runs (it is cheap and seeds the exact search).  With
    ``"auto"`` the exact solver is used when the problem has at most
    :data:`AUTO_EXACT_MAX_COMPONENTS` components.
    """
    if method not in ("exact", "heuristic", "auto"):
        raise ProblemError("method must be 'exact', 'heuristic' or 'auto'")
    if node_limit < 1:
        raise ProblemError("node_limit must be positive")

    t0 = time.perf_counter()
    h_schedule = solve_heuristic(problem)
    h_seconds = time.perf_counter() - t0
    h_npv = schedule_npv(problem, h_schedule)

    use_exact = method == "exact" or (method == "auto" and problem.n <= AUTO_EXACT_MAX_COMPONENTS)
    result = SolveResult(
        method="heuristic",
        schedule=h_schedule,
        npv=h_npv,
        heuristic_schedule=h_schedule,
        heuristic_npv=h_npv,
        heuristic_seconds=h_seconds,
    )
    if use_exact:
        t0 = time.perf_counter()
        exact = solve_exact(problem, node_limit=node_limit, incumbent=h_schedule)
        result.exact_seconds = time.perf_counter() - t0
        result.method = "exact"
        result.exact_npv = exact.npv
        result.exact_nodes = exact.nodes
        result.proven_optimal = exact.proven_optimal
        if exact.npv >= h_npv:
            result.schedule, result.npv = exact.schedule, exact.npv
        if exact.proven_optimal:
            result.gap = (exact.npv - h_npv) / abs(exact.npv) if abs(exact.npv) > 1e-12 else 0.0

    problems = violations(problem, result.schedule)
    if problems:  # defensive: solvers must never return an infeasible schedule
        raise RuntimeError("solver returned an infeasible schedule: " + "; ".join(problems))
    return result
