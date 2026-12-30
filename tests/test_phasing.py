"""Tests for the sequencing model, evaluation and both solvers."""

import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

from phasing import (
    Problem,
    ProblemError,
    capex_profile,
    is_feasible,
    load_problem,
    schedule_npv,
    solve,
    solve_exact,
    solve_heuristic,
    summarise,
    violations,
)
from phasing.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "economic_zone.json"


def tiny() -> dict:
    """Road (pure cost) unlocks two plots; budget allows one item per period."""
    return {
        "name": "tiny",
        "horizon": 5,
        "discount_rate": 0.10,
        "budget": 100,
        "benefit_tail_periods": 5,
        "components": [
            {"id": "road", "cost": 100, "duration": 1},
            {"id": "plot_a", "cost": 100, "duration": 1, "benefit_per_period": 80, "jobs": 50, "predecessors": ["road"]},
            {"id": "plot_b", "cost": 100, "duration": 1, "benefit_per_period": 60, "jobs": 30, "predecessors": ["road"]},
        ],
    }


def random_problem(seed: int, n: int = 5, horizon: int = 5) -> dict:
    rng = random.Random(seed)
    comps = []
    for i in range(n):
        cost = rng.randint(5, 40)
        infra = rng.random() < 0.35
        comps.append(
            {
                "id": f"c{i}",
                "cost": cost,
                "duration": rng.randint(1, 3),
                "benefit_per_period": 0 if infra else round(cost * rng.uniform(0.15, 0.6), 1),
                "jobs": rng.randint(0, 500),
                "predecessors": [f"c{j}" for j in range(i) if rng.random() < 0.3],
            }
        )
    return {
        "horizon": horizon,
        "discount_rate": 0.1,
        "budget": [rng.randint(10, 30) for _ in range(horizon)],
        "benefit_tail_periods": rng.choice([0, 5]),
        "carry_over_unspent": rng.random() < 0.3,
        "components": comps,
    }


def brute_force(problem: Problem) -> float:
    """Best NPV by enumerating every combination of start periods."""
    ids = [c.id for c in problem.components]
    options = [[None] + list(range(1, problem.horizon - c.duration + 2)) for c in problem.components]
    best = 0.0
    for combo in itertools.product(*options):
        schedule = {cid: s for cid, s in zip(ids, combo) if s is not None}
        if is_feasible(problem, schedule):
            best = max(best, schedule_npv(problem, schedule))
    return best


def test_npv_of_single_component_by_hand():
    raw = {
        "horizon": 5,
        "discount_rate": 0.10,
        "budget": 100,
        "components": [{"id": "x", "cost": 100, "duration": 1, "benefit_per_period": 30}],
    }
    p = Problem.from_dict(raw)
    # built in period 1, earns 30 in periods 2..5
    expected = -100 / 1.1 + 30 * sum(1.1**-t for t in range(2, 6))
    assert schedule_npv(p, {"x": 1}) == pytest.approx(expected)
    assert schedule_npv(p, {"x": 1}) == pytest.approx(-4.4582, abs=1e-4)
    # benefits counted three periods beyond the horizon
    raw["benefit_tail_periods"] = 3
    p3 = Problem.from_dict(raw)
    assert schedule_npv(p3, {"x": 1}) == pytest.approx(-100 / 1.1 + 30 * sum(1.1**-t for t in range(2, 9)))
    # a two-period build spreads the cost evenly
    raw["components"][0]["duration"] = 2
    p2 = Problem.from_dict(raw)
    assert schedule_npv(p2, {"x": 2}) == pytest.approx(
        -50 / 1.1**2 - 50 / 1.1**3 + 30 * sum(1.1**-t for t in range(4, 9))
    )
    assert np.allclose(capex_profile(p2, {"x": 2}), [0, 50, 50, 0, 0])


def test_tiny_instance_optimum_by_hand():
    p = Problem.from_dict(tiny())
    result = solve(p, method="exact")
    # only one item fits per period: road first, then the stronger plot, then the weaker one
    assert result.schedule == {"road": 1, "plot_a": 2, "plot_b": 3}
    # benefits run to period 10 (horizon 5 plus a 5-period tail)
    d = [1.1**-t for t in range(11)]
    expected = -100 * d[1] + (-100 * d[2] + 80 * sum(d[3:])) + (-100 * d[3] + 60 * sum(d[4:]))
    assert result.npv == pytest.approx(expected)
    assert result.proven_optimal and result.gap == pytest.approx(0.0)
    assert result.npv == pytest.approx(brute_force(p))


@pytest.mark.parametrize("seed", range(12))
def test_exact_matches_brute_force_and_heuristic_is_feasible(seed):
    p = Problem.from_dict(random_problem(seed))
    best = brute_force(p)
    exact = solve_exact(p)
    assert exact.proven_optimal
    assert exact.npv == pytest.approx(best, abs=1e-8)
    assert violations(p, exact.schedule) == []
    assert schedule_npv(p, exact.schedule) == pytest.approx(exact.npv)

    heuristic = solve_heuristic(p)
    assert violations(p, heuristic) == []  # never breaks budget or precedence
    assert schedule_npv(p, heuristic) <= best + 1e-8  # and can never beat the optimum
    assert schedule_npv(p, heuristic) >= 0.0  # doing nothing is always available


@pytest.mark.parametrize("seed", range(100, 106))
def test_heuristic_respects_constraints_on_larger_instances(seed):
    p = Problem.from_dict(random_problem(seed, n=18, horizon=12))
    schedule = solve_heuristic(p)
    assert violations(p, schedule) == []
    capex = capex_profile(p, schedule)
    budget = p.budget[1:]
    if p.carry_over_unspent:
        assert np.all(np.cumsum(capex) <= np.cumsum(budget) + 1e-9)
    else:
        assert np.all(capex <= budget + 1e-9)
    for cid, start in schedule.items():
        comp = p.components[p.index[cid]]
        for pred in comp.predecessors:
            pred_comp = p.components[p.index[pred]]
            assert pred in schedule
            assert schedule[pred] + pred_comp.duration <= start


def test_unprofitable_and_useless_components_are_not_built():
    raw = tiny()
    raw["components"].append({"id": "monument", "cost": 50, "duration": 1})  # cost, no benefit, unlocks nothing
    raw["components"].append({"id": "loss_maker", "cost": 90, "duration": 1, "benefit_per_period": 5})
    p = Problem.from_dict(raw)
    for method in ("exact", "heuristic"):
        schedule = solve(p, method=method).schedule
        assert "monument" not in schedule and "loss_maker" not in schedule
        assert "road" in schedule  # pure cost, but it enables the plots


def test_enabling_infrastructure_is_skipped_when_it_does_not_pay():
    raw = tiny()
    raw["components"][0]["cost"] = 100  # road
    raw["components"][1]["benefit_per_period"] = 20
    raw["components"][2]["benefit_per_period"] = 10
    p = Problem.from_dict(raw)
    result = solve(p, method="exact")
    assert result.schedule == {} and result.npv == 0.0


def test_budget_carry_over_enables_lumpy_investment():
    raw = {
        "horizon": 4,
        "discount_rate": 0.0,
        "budget": 40,
        "components": [{"id": "plant", "cost": 60, "duration": 1, "benefit_per_period": 50}],
    }
    assert solve(Problem.from_dict(raw), method="exact").schedule == {}  # 60 never fits into 40
    raw["carry_over_unspent"] = True
    p = Problem.from_dict(raw)
    result = solve(p, method="exact")
    assert result.schedule == {"plant": 2}  # 80 accumulated by period 2
    assert result.npv == pytest.approx(-60 + 2 * 50)
    assert solve_heuristic(p) == {"plant": 2}


def test_violations_are_detected():
    p = Problem.from_dict(tiny())
    assert any("budget" in v for v in violations(p, {"road": 1, "plot_a": 2, "plot_b": 2}))
    assert any("before prerequisite" in v for v in violations(p, {"road": 2, "plot_a": 2}))
    assert any("prerequisite 'road' is not" in v for v in violations(p, {"plot_a": 2}))
    assert any("outside the horizon" in v for v in violations(p, {"road": 6}))
    assert violations(p, {"road": 1, "plot_a": 2}) == []
    with pytest.raises(ProblemError, match="unknown component"):
        violations(p, {"bridge": 1})


def test_summary_tables_jobs_and_readiness():
    p = Problem.from_dict(tiny())
    s = summarise(p, {"road": 1, "plot_a": 2, "plot_b": 3})
    assert np.allclose(s.capex, [100, 100, 100, 0, 0])
    assert np.allclose(s.benefit, [0, 0, 80, 140, 140])
    assert s.tail_npv == pytest.approx(140 * sum(1.1**-t for t in range(6, 11)))
    assert np.allclose(s.jobs, [0, 0, 50, 80, 80])
    assert s.cumulative_npv[-1] + s.tail_npv == pytest.approx(s.npv)
    assert s.npv == pytest.approx(schedule_npv(p, {"road": 1, "plot_a": 2, "plot_b": 3}))
    assert s.readiness_ok and len(s.readiness) == 2 and s.violations == []
    bad = summarise(p, {"road": 2, "plot_a": 2})
    assert not bad.readiness_ok and bad.violations


def test_earliest_start_is_respected():
    raw = tiny()
    raw["components"][1]["earliest_start"] = 4  # parcel A's land is only available from period 4
    p = Problem.from_dict(raw)
    result = solve(p, method="exact")
    assert result.schedule.get("plot_a", 4) >= 4
    assert result.npv == pytest.approx(brute_force(p))


def test_node_limit_returns_feasible_unproven_solution():
    p = load_problem(EXAMPLE)
    result = solve(p, method="exact", node_limit=50)
    assert not result.proven_optimal and result.gap is None
    assert violations(p, result.schedule) == []
    assert result.npv >= result.heuristic_npv - 1e-9


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r["components"][0].update(predecessors=["plot_a"]), "cycle"),
        (lambda r: r["components"][1].update(predecessors=["bridge"]), "unknown predecessor"),
        (lambda r: r.update(budget=[100, 100]), "one number per period"),
        (lambda r: r["components"].append(dict(r["components"][0])), "duplicate component id"),
        (lambda r: r["components"][0].update(duration=9), "exceeds the horizon"),
        (lambda r: r["components"][0].update(cost=-5), "'cost' must be >= 0"),
        (lambda r: r.update(dicount_rate=0.1), "unknown field"),
        (lambda r: r.pop("horizon"), "missing required field 'horizon'"),
    ],
)
def test_validation_errors_are_helpful(mutate, message):
    raw = tiny()
    mutate(raw)
    with pytest.raises(ProblemError, match=message):
        Problem.from_dict(raw)


def test_example_file_solves_to_proven_optimum():
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert "SYNTHETIC" in raw["note"].upper()
    p = load_problem(EXAMPLE)
    result = solve(p, method="auto")
    assert result.method == "exact" and result.proven_optimal
    assert result.npv >= result.heuristic_npv - 1e-9
    assert 0.0 <= result.gap < 0.05
    s = summarise(p, result.schedule)
    assert s.readiness_ok and not s.violations
    assert np.all(s.capex <= s.budget + 1e-9)
    # plots cannot start until the trunk road and substation are complete
    assert result.schedule["plots_a"] >= max(result.schedule["trunk_road"], result.schedule["substation"]) + 2


def test_cli_solve(tmp_path, capsys):
    csv_path, json_path = tmp_path / "s.csv", tmp_path / "r.json"
    code = main(["solve", str(EXAMPLE), "--method", "auto", "--csv", str(csv_path), "--json", str(json_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "SCHEDULE" in out and "INFRASTRUCTURE-READINESS CHECK" in out and "SYNTHETIC" in out
    assert "proven optimal" in out
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["readiness_ok"] is True and payload["proven_optimal"] is True
    assert csv_path.read_text(encoding="utf-8").startswith("id,name,start,finish")
    assert main(["solve", str(EXAMPLE), "--method", "heuristic"]) == 0
    assert "Exact solver not run" in capsys.readouterr().out
    assert main(["solve", str(tmp_path / "missing.json")]) == 2
    assert "error:" in capsys.readouterr().err
