"""Problem definition for investment sequencing: dataclasses and validation.

Periods are numbered 1 .. ``horizon``.  A component that starts in period
``s`` with duration ``d`` is under construction in periods ``s .. s + d - 1``
and delivers its benefit (and jobs) from period ``s + d`` onwards.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ProblemError", "Component", "Problem", "load_problem"]

_REQUIRED = object()


class ProblemError(ValueError):
    """Raised when a problem definition is invalid."""


def _check_keys(data: Any, allowed: tuple[str, ...], ctx: str) -> None:
    if not isinstance(data, dict):
        raise ProblemError(f"{ctx}: expected a JSON object, got {type(data).__name__}")
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ProblemError(f"{ctx}: unknown field(s) {unknown}; allowed fields are {sorted(allowed)}")


def _num(
    data: dict,
    key: str,
    ctx: str,
    *,
    default: Any = _REQUIRED,
    lo: float | None = None,
    hi: float | None = None,
    integer: bool = False,
) -> Any:
    if key not in data or data[key] is None:
        if default is _REQUIRED:
            raise ProblemError(f"{ctx}: missing required field '{key}'")
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProblemError(f"{ctx}: '{key}' must be a number, got {value!r}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ProblemError(f"{ctx}: '{key}' must be finite")
    if integer:
        if float(value) != int(value):
            raise ProblemError(f"{ctx}: '{key}' must be a whole number, got {value!r}")
        value = int(value)
    else:
        value = float(value)
    if lo is not None and value < lo:
        raise ProblemError(f"{ctx}: '{key}' must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ProblemError(f"{ctx}: '{key}' must be <= {hi}, got {value}")
    return value


@dataclass(frozen=True)
class Component:
    """A candidate infrastructure package or land parcel."""

    id: str
    name: str
    cost: float
    duration: int
    benefit_per_period: float = 0.0
    jobs: float = 0.0
    predecessors: tuple[str, ...] = ()
    earliest_start: int = 1

    @classmethod
    def from_dict(cls, data: Any, ctx: str) -> "Component":
        _check_keys(
            data,
            ("id", "name", "cost", "duration", "benefit_per_period", "jobs", "predecessors",
             "earliest_start", "note"),
            ctx,
        )
        cid = data.get("id")
        if not isinstance(cid, str) or not cid:
            raise ProblemError(f"{ctx}: 'id' must be a non-empty string")
        preds = data.get("predecessors", [])
        if not isinstance(preds, list) or not all(isinstance(p, str) for p in preds):
            raise ProblemError(f"{ctx} ('{cid}'): 'predecessors' must be a list of component ids")
        if len(set(preds)) != len(preds):
            raise ProblemError(f"{ctx} ('{cid}'): 'predecessors' contains duplicates")
        name = data.get("name", cid)
        if not isinstance(name, str):
            raise ProblemError(f"{ctx} ('{cid}'): 'name' must be a string")
        return cls(
            id=cid,
            name=name,
            cost=_num(data, "cost", ctx, lo=0.0),
            duration=_num(data, "duration", ctx, lo=1, integer=True),
            benefit_per_period=_num(data, "benefit_per_period", ctx, default=0.0, lo=0.0),
            jobs=_num(data, "jobs", ctx, default=0.0, lo=0.0),
            predecessors=tuple(preds),
            earliest_start=_num(data, "earliest_start", ctx, default=1, lo=1, integer=True),
        )


@dataclass
class Problem:
    """A validated sequencing problem with pre-computed helper tables.

    Attributes of interest to solvers:

    * ``order`` - component indices in a topological order;
    * ``preds`` / ``succs`` - direct predecessors / successors by index;
    * ``ancestors`` / ``descendants`` - transitive closures by index;
    * ``value[i, s]`` - NPV contribution of component ``i`` when it starts in
      period ``s`` (``-inf`` where the start is not allowed);
    * ``budget[t]`` - capital budget of period ``t`` (index 0 is unused).
    """

    name: str
    horizon: int
    discount_rate: float
    budget: np.ndarray
    components: tuple[Component, ...]
    carry_over_unspent: bool = False
    benefit_tail_periods: int = 0
    period_label: str = "period"
    money_unit: str = ""
    note: str = ""
    index: dict[str, int] = field(init=False)
    preds: list[tuple[int, ...]] = field(init=False)
    succs: list[tuple[int, ...]] = field(init=False)
    order: tuple[int, ...] = field(init=False)
    ancestors: list[frozenset[int]] = field(init=False)
    descendants: list[frozenset[int]] = field(init=False)
    discount: np.ndarray = field(init=False)
    value: np.ndarray = field(init=False)
    cum_budget: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        comps = self.components
        n, H = len(comps), self.horizon
        self.index = {}
        for i, comp in enumerate(comps):
            if comp.id in self.index:
                raise ProblemError(f"duplicate component id '{comp.id}'")
            self.index[comp.id] = i
        preds: list[tuple[int, ...]] = []
        for comp in comps:
            for p in comp.predecessors:
                if p not in self.index:
                    raise ProblemError(f"component '{comp.id}': unknown predecessor '{p}'")
                if p == comp.id:
                    raise ProblemError(f"component '{comp.id}' lists itself as a predecessor")
            preds.append(tuple(self.index[p] for p in comp.predecessors))
            if comp.duration > H:
                raise ProblemError(
                    f"component '{comp.id}': duration {comp.duration} exceeds the horizon {H}"
                )
        self.preds = preds
        succs: list[list[int]] = [[] for _ in range(n)]
        for i, ps in enumerate(preds):
            for p in ps:
                succs[p].append(i)
        self.succs = [tuple(s) for s in succs]

        # Kahn's algorithm: topological order and cycle detection
        indegree = [len(ps) for ps in preds]
        ready = [i for i in range(n) if indegree[i] == 0]
        order: list[int] = []
        while ready:
            i = ready.pop(0)
            order.append(i)
            for s in self.succs[i]:
                indegree[s] -= 1
                if indegree[s] == 0:
                    ready.append(s)
        if len(order) != n:
            cyclic = sorted(comps[i].id for i in range(n) if indegree[i] > 0)
            raise ProblemError(f"precedence constraints contain a cycle involving {cyclic}")
        self.order = tuple(order)

        anc: list[set[int]] = [set() for _ in range(n)]
        for i in order:
            for p in preds[i]:
                anc[i] |= anc[p] | {p}
        desc: list[set[int]] = [set() for _ in range(n)]
        for i in reversed(order):
            for s in self.succs[i]:
                desc[i] |= desc[s] | {s}
        self.ancestors = [frozenset(a) for a in anc]
        self.descendants = [frozenset(d) for d in desc]

        last = H + self.benefit_tail_periods
        self.discount = (1.0 + self.discount_rate) ** (-np.arange(last + 1, dtype=float))
        self.cum_budget = np.cumsum(self.budget)
        value = np.full((n, H + 2), -np.inf)
        for i, comp in enumerate(comps):
            d = comp.duration
            for s in range(comp.earliest_start, H - d + 2):
                capex = comp.cost / d * self.discount[s : s + d].sum()
                benefit = comp.benefit_per_period * self.discount[s + d : last + 1].sum()
                value[i, s] = benefit - capex
        self.value = value

    @property
    def n(self) -> int:
        """Number of components."""
        return len(self.components)

    @classmethod
    def from_dict(cls, data: Any) -> "Problem":
        """Build and validate a problem from a decoded JSON object."""
        ctx = "problem"
        _check_keys(
            data,
            ("name", "note", "description", "horizon", "discount_rate", "budget", "components",
             "carry_over_unspent", "benefit_tail_periods", "period_label", "money_unit"),
            ctx,
        )
        horizon = _num(data, "horizon", ctx, lo=1, hi=200, integer=True)
        if "budget" not in data:
            raise ProblemError("problem: missing required field 'budget'")
        raw_budget = data["budget"]
        if isinstance(raw_budget, list):
            if len(raw_budget) != horizon:
                raise ProblemError(
                    f"problem: 'budget' has {len(raw_budget)} entries but the horizon is {horizon} "
                    "periods; give one number per period or a single number for all periods"
                )
            values = [_num({"budget": b}, "budget", f"problem.budget[{k}]", lo=0.0) for k, b in enumerate(raw_budget)]
        else:
            values = [_num(data, "budget", ctx, lo=0.0)] * horizon
        budget = np.array([0.0] + values)
        comps_raw = data.get("components")
        if not isinstance(comps_raw, list) or not comps_raw:
            raise ProblemError("problem: 'components' must be a non-empty list")
        carry = data.get("carry_over_unspent", False)
        if not isinstance(carry, bool):
            raise ProblemError("problem: 'carry_over_unspent' must be true or false")
        for key in ("name", "note", "period_label", "money_unit"):
            if key in data and not isinstance(data[key], str):
                raise ProblemError(f"problem: '{key}' must be a string")
        return cls(
            name=data.get("name", "Unnamed problem"),
            horizon=horizon,
            discount_rate=_num(data, "discount_rate", ctx, lo=0.0, hi=1.0),
            budget=budget,
            components=tuple(Component.from_dict(c, f"components[{i}]") for i, c in enumerate(comps_raw)),
            carry_over_unspent=carry,
            benefit_tail_periods=_num(data, "benefit_tail_periods", ctx, default=0, lo=0, hi=200, integer=True),
            period_label=data.get("period_label", "period"),
            money_unit=data.get("money_unit", ""),
            note=data.get("note", ""),
        )


def load_problem(path: str | Path) -> Problem:
    """Load and validate a problem definition from a JSON file."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProblemError(f"cannot read problem file '{p}': {exc.strerror or exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProblemError(f"'{p}' is not valid JSON: {exc}") from exc
    return Problem.from_dict(data)
