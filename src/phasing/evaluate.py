"""Evaluation of schedules: feasibility, NPV, capex profile and reporting tables.

A *schedule* maps component ids to start periods; components that are absent
from the mapping are not built.  The functions here are independent of the
solvers and are used to verify every solution they return.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .model import Problem, ProblemError

__all__ = [
    "Schedule",
    "capex_profile",
    "schedule_npv",
    "violations",
    "is_feasible",
    "ReadinessCheck",
    "ScheduleSummary",
    "summarise",
]

Schedule = dict[str, int]
TOL = 1e-9


def _to_index(problem: Problem, schedule: Mapping[str, int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for cid, start in schedule.items():
        if cid not in problem.index:
            raise ProblemError(f"schedule refers to unknown component '{cid}'")
        if isinstance(start, bool) or int(start) != start:
            raise ProblemError(f"start period of '{cid}' must be a whole number, got {start!r}")
        out[problem.index[cid]] = int(start)
    return out


def usage_of(problem: Problem, starts: Mapping[int, int]) -> np.ndarray:
    """Capex per period (index 0 unused) for index-keyed ``starts``."""
    usage = np.zeros(problem.horizon + 1)
    for i, s in starts.items():
        comp = problem.components[i]
        usage[s : s + comp.duration] += comp.cost / comp.duration
    return usage


def fits(problem: Problem, usage: np.ndarray, i: int, s: int) -> bool:
    """Can component ``i`` start in period ``s`` given capex already committed?"""
    comp = problem.components[i]
    d, H = comp.duration, problem.horizon
    if s < comp.earliest_start or s + d - 1 > H:
        return False
    per = comp.cost / d
    if not problem.carry_over_unspent:
        return bool(np.all(usage[s : s + d] + per <= problem.budget[s : s + d] + TOL))
    extra = per * np.minimum(np.arange(1, H - s + 2), d)  # added cumulative spend from s onwards
    cum = np.cumsum(usage)[s:] + extra
    return bool(np.all(cum <= problem.cum_budget[s:] + TOL))


def npv_of(problem: Problem, starts: Mapping[int, int]) -> float:
    """NPV for index-keyed ``starts`` (no feasibility check)."""
    return float(sum(problem.value[i, s] for i, s in starts.items()))


def violations_of(problem: Problem, starts: Mapping[int, int]) -> list[str]:
    """Human-readable list of constraint violations for index-keyed ``starts``."""
    out: list[str] = []
    comps, H = problem.components, problem.horizon
    for i, s in starts.items():
        comp = comps[i]
        if s < 1 or s + comp.duration - 1 > H:
            out.append(f"'{comp.id}' (periods {s}-{s + comp.duration - 1}) lies outside the horizon 1-{H}")
        elif s < comp.earliest_start:
            out.append(f"'{comp.id}' starts in period {s}, before its earliest start {comp.earliest_start}")
        for p in problem.preds[i]:
            pred = comps[p]
            if p not in starts:
                out.append(f"'{comp.id}' is scheduled but its prerequisite '{pred.id}' is not")
            elif starts[p] + pred.duration - 1 >= s:
                out.append(
                    f"'{comp.id}' starts in period {s} before prerequisite '{pred.id}' "
                    f"finishes (period {starts[p] + pred.duration - 1})"
                )
    if any("outside the horizon" in v for v in out):
        return out
    usage = usage_of(problem, starts)
    if problem.carry_over_unspent:
        cum = np.cumsum(usage)
        for t in range(1, H + 1):
            if cum[t] > problem.cum_budget[t] + TOL:
                out.append(
                    f"cumulative capex {cum[t]:,.2f} exceeds cumulative budget "
                    f"{problem.cum_budget[t]:,.2f} by period {t}"
                )
                break
    else:
        for t in range(1, H + 1):
            if usage[t] > problem.budget[t] + TOL:
                out.append(f"capex {usage[t]:,.2f} exceeds the budget {problem.budget[t]:,.2f} in period {t}")
    return out


def capex_profile(problem: Problem, schedule: Mapping[str, int]) -> np.ndarray:
    """Capital expenditure in periods 1 .. horizon (array of length ``horizon``)."""
    return usage_of(problem, _to_index(problem, schedule))[1:]


def schedule_npv(problem: Problem, schedule: Mapping[str, int]) -> float:
    """Net present value of ``schedule`` at the problem's discount rate.

    Raises :class:`ProblemError` if a start period is outside the allowed
    range for its component.
    """
    starts = _to_index(problem, schedule)
    for i, s in starts.items():
        if not (1 <= s <= problem.horizon + 1) or not np.isfinite(problem.value[i, s]):
            raise ProblemError(f"component '{problem.components[i].id}' cannot start in period {s}")
    return npv_of(problem, starts)


def violations(problem: Problem, schedule: Mapping[str, int]) -> list[str]:
    """List every budget, precedence or horizon violation of ``schedule``."""
    return violations_of(problem, _to_index(problem, schedule))


def is_feasible(problem: Problem, schedule: Mapping[str, int]) -> bool:
    """True when ``schedule`` satisfies all constraints."""
    return not violations(problem, schedule)


@dataclass
class ReadinessCheck:
    """Infrastructure-readiness result for one scheduled component with prerequisites."""

    component: str
    benefit_from: int
    prerequisites_ready_from: int
    ok: bool


@dataclass
class ScheduleSummary:
    """Reporting tables for a schedule.  Period arrays have length ``horizon``."""

    rows: list[tuple[str, str, int, int, float, float]]  # id, name, start, finish, cost, npv contribution
    not_built: list[str]
    capex: np.ndarray
    budget: np.ndarray
    benefit: np.ndarray
    cumulative_npv: np.ndarray
    tail_npv: float
    npv: float
    jobs: np.ndarray
    readiness: list[ReadinessCheck]
    violations: list[str]

    @property
    def readiness_ok(self) -> bool:
        return all(r.ok for r in self.readiness)


def summarise(problem: Problem, schedule: Mapping[str, int]) -> ScheduleSummary:
    """Build the schedule, capex, NPV, jobs and readiness tables for ``schedule``."""
    starts = _to_index(problem, schedule)
    H, comps = problem.horizon, problem.components
    last = H + problem.benefit_tail_periods
    benefit = np.zeros(last + 1)
    jobs = np.zeros(H + 1)
    rows = []
    for i, s in sorted(starts.items(), key=lambda kv: (kv[1], problem.order.index(kv[0]))):
        comp = comps[i]
        finish = s + comp.duration - 1
        benefit[finish + 1 :] += comp.benefit_per_period
        jobs[min(finish + 1, H + 1) :] += comp.jobs
        rows.append((comp.id, comp.name, s, finish, comp.cost, float(problem.value[i, s])))
    usage = usage_of(problem, starts)
    net = benefit.copy()
    net[: H + 1] -= usage
    discounted = net * problem.discount
    cumulative = np.cumsum(discounted)

    readiness: list[ReadinessCheck] = []
    for i, s in sorted(starts.items(), key=lambda kv: kv[1]):
        if not problem.preds[i]:
            continue
        comp = comps[i]
        ready_from = max(
            (starts[p] + comps[p].duration if p in starts else H + 1_000_000) for p in problem.preds[i]
        )
        benefit_from = s + comp.duration
        # the component must not even start (let alone earn) before its prerequisites are complete
        readiness.append(ReadinessCheck(comp.id, benefit_from, ready_from, ok=s >= ready_from))

    return ScheduleSummary(
        rows=rows,
        not_built=[c.id for i, c in enumerate(comps) if i not in starts],
        capex=usage[1:],
        budget=problem.budget[1:].copy(),
        benefit=benefit[1 : H + 1],
        cumulative_npv=cumulative[1 : H + 1],
        tail_npv=float(discounted[H + 1 :].sum()),
        npv=float(cumulative[-1]),
        jobs=jobs[1:],
        readiness=readiness,
        violations=violations_of(problem, starts),
    )
