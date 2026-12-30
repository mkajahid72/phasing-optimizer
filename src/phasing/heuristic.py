"""Greedy construction plus local-search improvement.

1. *Greedy construction.*  Candidate "bundles" are built for every component
   that is not yet scheduled: (a) the component together with its unscheduled
   prerequisites, and (b) the component, all its unscheduled dependants and
   everything those need.  Each bundle is inserted tentatively, every member
   at its earliest budget- and precedence-feasible start, after which pure
   cost items are delayed to just before they are needed.  The bundle with
   the highest ratio of NPV gain to capital cost is kept; this repeats until
   no bundle adds value.  A second start ranks bundles by absolute NPV gain;
   the better of the two final schedules is returned.
2. *Local search.*  The schedule is improved with shift moves (one component,
   or a component with all its dependants, to another start period), swaps of
   two start periods, re-sequencing (two components exchange places in the
   build order and the schedule is rebuilt, each component at its earliest
   feasible start, after which components are delayed wherever a later
   start is worth more), drops (a component and its dependants), and
   drop-and-refill moves, until none of them increases NPV.

Every accepted move is checked against the full constraint set, so the
result is always feasible.  The method is deterministic.
"""

from __future__ import annotations

from typing import Iterable

from .evaluate import fits, npv_of, usage_of, violations_of
from .model import Problem

__all__ = ["solve_heuristic"]

EPS = 1e-9


def _priority_order(problem: Problem, members: Iterable[int]) -> list[int]:
    """Topological order of ``members``; ties broken by benefit-cost ratio."""
    rank = {i: k for k, i in enumerate(problem.order)}

    def ratio(i: int) -> float:
        comp = problem.components[i]
        return comp.benefit_per_period / comp.cost if comp.cost > 0 else float("inf")

    pending = set(members)
    out: list[int] = []
    while pending:
        ready = [i for i in pending if not any(p in pending for p in problem.preds[i])]
        ready.sort(key=lambda i: (-ratio(i), rank[i]))
        nxt = ready[0]
        out.append(nxt)
        pending.remove(nxt)
    return out


def _insert(problem: Problem, starts: dict[int, int], members: Iterable[int]) -> dict[int, int] | None:
    """Insert ``members`` at their earliest feasible starts; ``None`` if impossible."""
    trial = dict(starts)
    usage = usage_of(problem, trial)
    comps, H = problem.components, problem.horizon
    for i in _priority_order(problem, members):
        comp = comps[i]
        lo = comp.earliest_start
        for p in problem.preds[i]:
            if p not in trial:
                return None
            lo = max(lo, trial[p] + comps[p].duration)
        placed = False
        for s in range(lo, H - comp.duration + 2):
            if fits(problem, usage, i, s):
                trial[i] = s
                usage[s : s + comp.duration] += comp.cost / comp.duration
                placed = True
                break
        if not placed:
            return None
    return trial


def _bundles(problem: Problem, starts: dict[int, int]) -> list[frozenset[int]]:
    seen: set[frozenset[int]] = set()
    out: list[frozenset[int]] = []
    for i in problem.order:
        if i in starts:
            continue
        single = frozenset(a for a in problem.ancestors[i] if a not in starts) | {i}
        group = {i} | set(problem.descendants[i])
        closure = set(group)
        for g in group:
            closure |= problem.ancestors[g]
        full = frozenset(c for c in closure if c not in starts)
        for bundle in (single, full):
            if bundle not in seen:
                seen.add(bundle)
                out.append(bundle)
    return out


def _greedy_fill(
    problem: Problem,
    starts: dict[int, int],
    rule: str = "ratio",
    exclude: frozenset[int] = frozenset(),
) -> dict[int, int]:
    """Repeatedly add the best bundle until none adds value.

    ``rule`` ranks bundles by NPV gain per unit of capital (``"ratio"``) or
    by absolute NPV gain (``"gain"``).  Components in ``exclude`` are not added.
    """
    current = dict(starts)
    current_npv = npv_of(problem, current)
    while True:
        best: tuple[tuple[float, float], dict[int, int]] | None = None
        for bundle in _bundles(problem, current):
            if bundle & exclude:
                continue
            trial = _insert(problem, current, bundle)
            if trial is None:
                continue
            trial = _delay_where_better(problem, trial)  # just-in-time enabling works
            gain = npv_of(problem, trial) - current_npv
            if gain <= EPS:
                continue
            cost = sum(problem.components[i].cost for i in bundle)
            ratio = gain / cost if cost > 0 else float("inf")
            key = (ratio, gain) if rule == "ratio" else (gain, ratio)
            if best is None or key > best[0]:
                best = (key, trial)
        if best is None:
            return current
        current = best[1]
        current_npv = npv_of(problem, current)


def _rebuild(problem: Problem, sequence: list[int]) -> dict[int, int] | None:
    """Serial schedule generation: place ``sequence`` in order, each at its earliest start.

    A component whose prerequisites are not yet placed waits until they are.
    """
    trial: dict[int, int] = {}
    usage = usage_of(problem, trial)
    comps, H = problem.components, problem.horizon
    pending = list(sequence)
    while pending:
        i = next((c for c in pending if all(p in trial for p in problem.preds[c])), None)
        if i is None:
            return None
        pending.remove(i)
        comp = comps[i]
        lo = max([comp.earliest_start] + [trial[p] + comps[p].duration for p in problem.preds[i]])
        for s in range(lo, H - comp.duration + 2):
            if fits(problem, usage, i, s):
                trial[i] = s
                usage[s : s + comp.duration] += comp.cost / comp.duration
                break
        else:
            return None
    return trial


def _delay_where_better(problem: Problem, starts: dict[int, int]) -> dict[int, int]:
    """Move each component (dependants first) to its best feasible later start."""
    current = dict(starts)
    comps, H = problem.components, problem.horizon
    for i in reversed(problem.order):
        if i not in current:
            continue
        comp = comps[i]
        s0 = current[i]
        latest = H - comp.duration + 1
        for succ in problem.succs[i]:
            if succ in current:
                latest = min(latest, current[succ] - comp.duration)
        candidates = [s for s in range(s0 + 1, latest + 1) if problem.value[i, s] > problem.value[i, s0] + EPS]
        if not candidates:
            continue
        without = {k: v for k, v in current.items() if k != i}
        usage = usage_of(problem, without)
        for s in sorted(candidates, key=lambda c: -problem.value[i, c]):
            if fits(problem, usage, i, s):
                current[i] = s
                break
    return current


def _feasible(problem: Problem, starts: dict[int, int]) -> bool:
    return not violations_of(problem, starts)


def _local_search(
    problem: Problem, starts: dict[int, int], max_rounds: int, resequence_window: int = 6
) -> dict[int, int]:
    current = dict(starts)
    best_npv = npv_of(problem, current)
    comps, H = problem.components, problem.horizon

    def accept(trial: dict[int, int]) -> bool:
        nonlocal current, best_npv
        for k, start in trial.items():
            if start < 1 or start + comps[k].duration - 1 > H:
                return False
        value = npv_of(problem, trial)
        if value > best_npv + EPS and _feasible(problem, trial):
            current, best_npv = trial, value
            return True
        return False

    for _ in range(max_rounds):
        improved = False

        # shift one component, or a component together with its dependants
        for i in problem.order:
            if i not in current:
                continue
            for s in range(1, H - comps[i].duration + 2):
                if s == current[i]:
                    continue
                block = [i] + [d for d in problem.descendants[i] if d in current]
                trial = dict(current)
                trial[i] = s
                if accept(trial):
                    improved = True
                    continue
                if len(block) > 1:
                    delta = s - current[i]
                    trial = dict(current)
                    for b in block:
                        trial[b] = current[b] + delta
                    if accept(trial):
                        improved = True

        # swap the start periods of two components
        scheduled = [i for i in problem.order if i in current]
        for a_pos, a in enumerate(scheduled):
            for b in scheduled[a_pos + 1 :]:
                if current[a] == current[b]:
                    continue
                trial = dict(current)
                trial[a], trial[b] = current[b], current[a]
                if accept(trial):
                    improved = True

        # exchange two nearby components in the build sequence and rebuild
        sequence = sorted(current, key=lambda c: (current[c], problem.order.index(c)))
        for a_pos in range(len(sequence)):
            for b_pos in range(a_pos + 1, min(a_pos + 1 + resequence_window, len(sequence))):
                candidate = list(sequence)
                candidate[a_pos], candidate[b_pos] = candidate[b_pos], candidate[a_pos]
                rebuilt = _rebuild(problem, candidate)
                if rebuilt is not None and accept(_delay_where_better(problem, rebuilt)):
                    improved = True
                    sequence = sorted(current, key=lambda c: (current[c], problem.order.index(c)))

        # drop a component with its dependants, optionally refilling the freed budget
        for i in list(problem.order):
            if i not in current:
                continue
            dropped = {i} | {d for d in problem.descendants[i] if d in current}
            reduced = {k: v for k, v in current.items() if k not in dropped}
            if accept(reduced):
                improved = True
                continue
            if accept(_greedy_fill(problem, reduced)):
                improved = True
                continue
            # refill without the dropped components, then let them compete again
            refilled = _greedy_fill(problem, reduced, exclude=frozenset(dropped))
            if accept(_greedy_fill(problem, refilled)) or accept(refilled):
                improved = True

        # add anything that has become worthwhile
        if accept(_greedy_fill(problem, current)):
            improved = True

        if not improved:
            break
    return current


def solve_heuristic(problem: Problem, max_rounds: int = 50) -> dict[str, int]:
    """Return a feasible schedule (component id -> start period) with high NPV.

    The result is not guaranteed to be optimal; compare it with
    :func:`phasing.exact.solve_exact` on small instances.
    """
    best: dict[int, int] = {}
    best_npv = 0.0
    for rule in ("ratio", "gain"):
        candidate = _local_search(problem, _greedy_fill(problem, {}, rule=rule), max_rounds)
        value = npv_of(problem, candidate)
        if value > best_npv + EPS:
            best, best_npv = candidate, value
    starts = best
    assert not violations_of(problem, starts), "internal error: heuristic produced an infeasible schedule"
    return {problem.components[i].id: s for i, s in sorted(starts.items(), key=lambda kv: (kv[1], kv[0]))}
