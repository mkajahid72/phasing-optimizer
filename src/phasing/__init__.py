"""phasing: investment sequencing optimizer for multi-phase development.

Typical use::

    from phasing import load_problem, solve, summarise

    problem = load_problem("examples/economic_zone.json")
    result = solve(problem, method="auto")
    print(result.schedule, result.npv)
"""

from .evaluate import capex_profile, is_feasible, schedule_npv, summarise, violations
from .exact import ExactResult, solve_exact
from .heuristic import solve_heuristic
from .model import Component, Problem, ProblemError, load_problem
from .solver import SolveResult, solve

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Component",
    "Problem",
    "ProblemError",
    "load_problem",
    "solve",
    "SolveResult",
    "solve_exact",
    "ExactResult",
    "solve_heuristic",
    "schedule_npv",
    "capex_profile",
    "violations",
    "is_feasible",
    "summarise",
]
