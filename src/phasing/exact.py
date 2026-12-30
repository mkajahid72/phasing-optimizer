"""Exact solver: depth-first branch-and-bound over start periods.

Components are branched in topological order.  For each one the solver tries
every feasible start period and the option "do not build".  A node is pruned
when ``value so far + optimistic bound on the rest`` cannot beat the
incumbent.  The bound relaxes the budget constraint for the remaining
components but keeps two valid restrictions:

* a component cannot start before its (assigned or still unassigned)
  prerequisites could finish, and
* it cannot finish before the cumulative budget left over by the committed
  components can pay for it and for all of its unassigned prerequisites.

Each remaining component then contributes ``max(0, best NPV over the start
periods still allowed)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .evaluate import violations_of
from .model import Problem

__all__ = ["ExactResult", "solve_exact"]

TOL = 1e-9


@dataclass
class ExactResult:
    """Outcome of :func:`solve_exact`."""

    schedule: dict[str, int]
    npv: float
    proven_optimal: bool
    nodes: int


def solve_exact(
    problem: Problem,
    node_limit: int = 2_000_000,
    incumbent: Mapping[str, int] | None = None,
) -> ExactResult:
    """Maximise NPV exactly by branch-and-bound.

    ``incumbent`` is an optional feasible schedule used as the starting lower
    bound (for example the heuristic solution).  If ``node_limit`` search
    nodes are exhausted, the best schedule found so far is returned with
    ``proven_optimal=False``.
    """
    n, H = problem.n, problem.horizon
    comps = problem.components
    order = problem.order
    dur = [c.duration for c in comps]
    cost = [c.cost for c in comps]
    per = [c.cost / c.duration for c in comps]
    earliest = [c.earliest_start for c in comps]
    preds = problem.preds
    ancestors = [tuple(a) for a in problem.ancestors]
    value = problem.value
    budget = [float(b) for b in problem.budget]
    cum_budget = [float(b) for b in problem.cum_budget]
    carry = problem.carry_over_unspent

    # sufmax[i][s] = best value of component i over all starts >= s
    sufmax = np.full((n, H + 3), -np.inf)
    for i in range(n):
        for s in range(H + 1, 0, -1):
            sufmax[i, s] = max(value[i, s], sufmax[i, s + 1])
    sufmax_l = sufmax.tolist()
    value_l = value.tolist()

    start = [0] * n  # 0 = undecided, -1 = not built, > 0 = start period
    usage = [0.0] * (H + 2)

    best_starts: dict[int, int] = {}
    best_value = 0.0  # building nothing is always feasible
    if incumbent:
        inc = {problem.index[cid]: int(s) for cid, s in incumbent.items()}
        if not violations_of(problem, inc):
            inc_value = float(sum(value[i, s] for i, s in inc.items()))
            if inc_value > best_value:
                best_starts, best_value = inc, inc_value

    nodes = 0
    aborted = False

    def fits(i: int, s: int) -> bool:
        d, p = dur[i], per[i]
        if not carry:
            for t in range(s, s + d):
                if usage[t] + p > budget[t] + TOL:
                    return False
            return True
        running = 0.0
        last = s + d - 1
        for t in range(1, H + 1):
            running += usage[t]
            if s <= t <= last:
                running += p
            if t >= s and running > cum_budget[t] + TOL:
                return False
        return True

    def bound(pos: int) -> float:
        free = [0.0] * (H + 1)
        running = 0.0
        for t in range(1, H + 1):
            running += usage[t]
            free[t] = cum_budget[t] - running
        lb_finish: dict[int, int | None] = {}
        total = 0.0
        for k in range(pos, n):
            i = order[k]
            lo = earliest[i]
            ok = True
            for p in preds[i]:
                sp = start[p]
                if sp == -1:
                    ok = False
                    break
                if sp > 0:
                    lo = max(lo, sp + dur[p])
                else:
                    fin = lb_finish[p]
                    if fin is None:
                        ok = False
                        break
                    lo = max(lo, fin + 1)
            if ok:
                need = cost[i]
                for a in ancestors[i]:
                    if start[a] == 0:
                        need += cost[a]
                funded = 0
                for t in range(1, H + 1):
                    if free[t] >= need - TOL:
                        funded = t
                        break
                if funded == 0:
                    ok = False
                else:
                    lo = max(lo, funded - dur[i] + 1)
                    if lo + dur[i] - 1 > H:
                        ok = False
            if not ok:
                lb_finish[i] = None
                continue
            lb_finish[i] = lo + dur[i] - 1
            v = sufmax_l[i][lo]
            if v > 0.0:
                total += v
        return total

    def search(pos: int, current: float) -> None:
        nonlocal nodes, aborted, best_value, best_starts
        nodes += 1
        if nodes > node_limit:
            aborted = True
            return
        if pos == n:
            if current > best_value + 1e-12:
                best_value = current
                best_starts = {i: s for i, s in enumerate(start) if s > 0}
            return
        if current + bound(pos) <= best_value + TOL:
            return
        i = order[pos]
        lo = earliest[i]
        buildable = True
        for p in preds[i]:
            if start[p] <= 0:
                buildable = False
                break
            lo = max(lo, start[p] + dur[p])
        if buildable:
            d, p_cost = dur[i], per[i]
            for s in range(lo, H - d + 2):
                if not fits(i, s):
                    continue
                for t in range(s, s + d):
                    usage[t] += p_cost
                start[i] = s
                search(pos + 1, current + value_l[i][s])
                for t in range(s, s + d):
                    usage[t] -= p_cost
                start[i] = 0
                if aborted:
                    return
        start[i] = -1
        search(pos + 1, current)
        start[i] = 0

    search(0, 0.0)

    schedule = {
        comps[i].id: s for i, s in sorted(best_starts.items(), key=lambda kv: (kv[1], kv[0]))
    }
    return ExactResult(schedule=schedule, npv=best_value, proven_optimal=not aborted, nodes=min(nodes, node_limit))
