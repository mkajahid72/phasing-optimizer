# phasing-optimizer

Investment sequencing optimizer for multi-phase development: decide which
infrastructure packages and land parcels to deliver, and in which period, so
as to maximise net present value under a per-period capital budget and
precedence constraints.

The Python package is called `phasing`. It is pure Python plus NumPy, with no
external solver.

Author: MKA Shahinoor Rahman Jahid

## The problem it addresses

Industrial parks, economic zones and other large land developments are built
in phases over many years with a limited capital budget each year. The order
of investment matters a great deal:

* serviced plots that are finished before the trunk road, power or water
  that they depend on cannot be leased, so capital sits idle and land stays
  underutilised;
* enabling infrastructure that is built years before anything uses it
  carries cost without revenue;
* spending the early budget on low-return components delays the ones that
  generate the cash flow and jobs that justify the programme.

Poor investment sequencing of this kind is one of the ways that stalled
investment arises in large development projects. Phasing plans are often drawn up
by judgement; this tool states the problem explicitly and searches for the
sequence with the highest NPV, reports how much of each period's budget is
used, and checks that no revenue-earning component is scheduled before its
prerequisites are complete.

## Install

Requires Python 3.10 or newer. The only dependency is NumPy.

```bash
git clone https://github.com/mkajahid72/phasing-optimizer.git
cd phasing-optimizer
pip install -e .
```

To run the tests: `pip install -e ".[test]"` then `python -m pytest -q`.

## Quickstart

The repository ships one example, `examples/economic_zone.json`: twelve
candidate components of a zone (trunk road, substation, water and effluent
plant, three blocks of plots, factory buildings, logistics hub and others)
over a ten-year horizon.

> **The example is synthetic.** Every component, cost, benefit and jobs
> figure is invented to demonstrate the tool. It does not describe any real
> zone, site or investment programme, and its results mean nothing beyond
> illustrating the output.

```bash
phasing solve examples/economic_zone.json
```

Output (solver run times vary from machine to machine):

```text
Problem: Illustrative Economic Zone (synthetic example)
Note: SYNTHETIC, ILLUSTRATIVE DATA ONLY. Every component, cost, benefit and jobs figure in this file is invented to demonstrate the tool; it does not describe any real zone, site or investment programme.
Horizon: 10 years | discount rate 10.00% | 12 components | no carry-over of unspent budget | benefits counted 10 years beyond the horizon

SOLVER
  Heuristic (greedy + local search)  NPV        60.26   (0.20 s)
  Exact (branch-and-bound)           NPV        60.26   (0.05 s, 6,758 nodes, proven optimal)
  Optimality gap of heuristic        0.00%

SCHEDULE (USD million)
  Component                            Start  Finish      Cost  NPV contrib.
  --------------------------------------------------------------------------
  Trunk road and main gate                 1       2      36.0        -31.24
  Power substation and grid link           1       2      28.0        -24.30
  Logistics hub and container yard         3       4      28.0         20.00
  Industrial plots, zone A                 3       3      20.0         39.21
  One-stop service centre                  3       3       6.0          2.12
  Standard factory buildings               4       5      34.0         34.51
  Water supply and effluent plant          5       6      24.0        -14.22
  Internal roads, eastern block            6       6      14.0         -7.90
  Industrial plots, zone B                 7       7      26.0         23.11
  Industrial plots, zone C                 8       9      30.0         16.94
  Rooftop solar on factory buildings       8       8      12.0          2.03
  --------------------------------------------------------------------------
  Total                                                  258.0         60.26
  Not built within the horizon: Worker housing

BY YEAR (USD million)
  Year         Capex    Budget    Used   Benefit    Cum. NPV      Jobs
  --------------------------------------------------------------------
  1             32.0      35.0     91%       0.0      -29.09         0
  2             32.0      35.0     91%       0.0      -55.54         0
  3             40.0      40.0    100%       0.0      -85.59         0
  4             31.0      40.0     78%      10.1      -99.86     4,150
  5             29.0      40.0     72%      17.6     -106.94     5,650
  6             26.0      35.0     74%      29.6     -104.91    11,650
  7             26.0      30.0     87%      29.6     -103.06    11,650
  8             27.0      30.0     90%      39.6      -97.19    16,650
  9             15.0      25.0     60%      42.0      -85.74    16,710
  10             0.0      25.0      0%      53.0      -65.30    22,210
  beyond                                               60.26   (adds 125.56 of discounted post-horizon benefit)
  Total NPV: 60.26

INFRASTRUCTURE-READINESS CHECK
  OK        Industrial plots, zone A: prerequisites in service from year 3, construction starts year 3, benefit from year 4
  OK        Logistics hub and container yard: prerequisites in service from year 3, construction starts year 3, benefit from year 5
  OK        One-stop service centre: prerequisites in service from year 3, construction starts year 3, benefit from year 4
  OK        Standard factory buildings: prerequisites in service from year 4, construction starts year 4, benefit from year 6
  OK        Water supply and effluent plant: prerequisites in service from year 3, construction starts year 5, benefit from year 7
  OK        Internal roads, eastern block: prerequisites in service from year 3, construction starts year 6, benefit from year 7
  OK        Industrial plots, zone B: prerequisites in service from year 7, construction starts year 7, benefit from year 8
  OK        Industrial plots, zone C: prerequisites in service from year 7, construction starts year 8, benefit from year 10
  OK        Rooftop solar on factory buildings: prerequisites in service from year 6, construction starts year 8, benefit from year 9
  Budget and precedence constraints: all satisfied.
```

Options:

```bash
phasing solve examples/economic_zone.json --method exact       # branch-and-bound
phasing solve examples/economic_zone.json --method heuristic   # greedy + local search only
phasing solve examples/economic_zone.json --method auto        # default: exact up to 14 components
phasing solve examples/economic_zone.json --node-limit 500000  # cap the exact search
phasing solve examples/economic_zone.json --csv schedule.csv --json result.json
```

### Python API

```python
from phasing import load_problem, solve, summarise, violations

problem = load_problem("examples/economic_zone.json")
result = solve(problem, method="auto")
print(result.schedule)            # {"trunk_road": 1, "substation": 1, ...}
print(result.npv, result.gap)     # best NPV and heuristic optimality gap

summary = summarise(problem, result.schedule)
print(summary.capex, summary.jobs, summary.readiness_ok)

# evaluate a hand-made plan against the same constraints
print(violations(problem, {"plots_a": 1}))
```

## Methods

**Model.** Periods are numbered 1 … *H* (the horizon). Component *i* has
cost *c<sub>i</sub>*, construction duration *d<sub>i</sub>* periods, a net
benefit *b<sub>i</sub>* per period once complete, and a set of
prerequisites *P<sub>i</sub>*. The decision is whether to build it and, if
so, its start period *s<sub>i</sub>*.

* It is under construction in periods *s<sub>i</sub>* … *s<sub>i</sub> + d<sub>i</sub> − 1*, spending *c<sub>i</sub> / d<sub>i</sub>* in each.
* It delivers *b<sub>i</sub>* (and its jobs) in every period from *s<sub>i</sub> + d<sub>i</sub>* to *H + K*, where *K* is `benefit_tail_periods`.

With discount rate *r* and cash flows at the end of each period, its
contribution to NPV is

    v_i(s) = − Σ_{t=s}^{s+d_i−1} (c_i / d_i) / (1 + r)^t  +  Σ_{t=s+d_i}^{H+K} b_i / (1 + r)^t

and the problem is

    maximise    Σ_{i built} v_i(s_i)
    subject to  s_i ≥ s_j + d_j  and j is built        for every built i and every j in P_i   (precedence)
                Σ_i capex_i(t) ≤ B_t                    for every period t                     (budget)
                e_i ≤ s_i  and  s_i + d_i − 1 ≤ H       (earliest start, completion within the horizon)

With `carry_over_unspent: true` the budget constraint becomes cumulative:
`Σ_{τ≤t} capex(τ) ≤ Σ_{τ≤t} B_τ` for every *t*.

Building nothing has NPV 0 and is always feasible, so the reported NPV is
never negative; a component is left out when it (together with the
infrastructure it needs) does not pay for itself or does not fit the budget.

**Exact solver (branch-and-bound).** Components are branched in topological
order. For each one the solver tries every feasible start period and the
option "do not build". A node is pruned when `value so far + upper bound on
the remaining components` cannot beat the best schedule found. The bound
drops the budget constraint for the remaining components but keeps two valid
restrictions: a component cannot start before its prerequisites could
finish, and cannot finish before the cumulative budget left by the already
fixed components can pay for it and all of its not-yet-fixed prerequisites.
Each remaining component then contributes `max(0, max_s v_i(s))` over the
starts still allowed. The search starts from the heuristic solution as
incumbent. If the node limit is reached, the best schedule found is returned
and clearly reported as *not proven optimal*.

**Heuristic (greedy + local search).**

1. *Greedy construction by benefit-cost ratio.* For every unscheduled
   component two candidate bundles are formed: the component with its
   unscheduled prerequisites, and the component with all its dependants and
   everything they need. Each bundle is inserted tentatively (members in
   precedence order, ties by `b_i / c_i`, each at its earliest feasible
   start; cost-only items are then delayed to just before they are needed).
   The bundle with the highest `NPV gain / capital cost` is kept, and the
   step repeats until no bundle adds value. A second run ranks bundles by
   absolute NPV gain.
2. *Local search.* Shift a component, or a component together with its
   dependants, to another start period; swap the start periods of two
   components; exchange two components in the build sequence and rebuild
   the schedule; drop a component and its dependants, with or without
   refilling the freed budget. Moves are accepted only if they increase NPV
   and the full constraint check passes; the search stops when no move helps.

The heuristic is deterministic. It has **no optimality guarantee**.

**Reported gap.** When the exact solver finishes, the tool reports
`gap = (exact NPV − heuristic NPV) / |exact NPV|`. With `--method heuristic`,
or when the node limit stops the exact search, the gap is reported as unknown.

**Infrastructure-readiness check.** Independently of the solvers, the report
recomputes for every scheduled component the period from which all of its
prerequisites are in service and flags a violation if construction (and
therefore benefit) would begin earlier. Budget and precedence constraints
are also re-verified on the final schedule.

## Input schema

Fields marked * are required.

**Top level**

| Field | Meaning |
| --- | --- |
| `name`, `note`, `description` | free text |
| `horizon` * | number of planning periods *H* |
| `discount_rate` * | per-period discount rate (0.10 = 10%) |
| `budget` * | capital budget: one number for every period, or a list of *H* numbers |
| `components` * | list of candidate components |
| `carry_over_unspent` | if true, unspent budget rolls forward (default false) |
| `benefit_tail_periods` | count benefits for this many periods beyond the horizon (default 0) |
| `period_label`, `money_unit` | labels used in the report, e.g. `"year"`, `"USD million"` |

**Component**

| Field | Meaning |
| --- | --- |
| `id` * | unique identifier |
| `name` | label used in the report (defaults to `id`) |
| `cost` * | total capital cost, spread evenly over the construction periods |
| `duration` * | construction periods (whole number ≥ 1) |
| `benefit_per_period` | net benefit per period once complete (default 0, i.e. pure enabling infrastructure) |
| `jobs` | jobs enabled once complete (default 0; reported, not optimised) |
| `predecessors` | ids of components that must be complete before this one starts |
| `earliest_start` | first period in which construction may start (default 1) |
| `note` | free text |

Cycles in the precedence graph, unknown predecessors, duplicate ids, a
budget list of the wrong length and unknown or out-of-range fields are
rejected with a message that names the problem.

## Limitations and assumptions

* **Not financial advice.** This is a planning aid. The schedule it returns
  is only as good as the cost, benefit and budget estimates supplied, and it
  is no substitute for engineering, market, legal or financial due diligence.
* **Simplified tax treatment.** Benefits and costs are taken as given,
  pre-tax; there is no tax, incentive, depreciation or financing model. Use
  net figures that already reflect whatever treatment you need.
* **Deterministic and static.** Costs, durations and benefits are known and
  fixed; there is no demand uncertainty, absorption risk, price response or
  interaction between components other than precedence.
* **Constant benefit.** A completed component earns the same benefit every
  period (no ramp-up or lease-up) and is never retired.
* **Even spending.** Cost is spread evenly over the construction periods;
  construction cannot be paused or split.
* **Finish-to-start precedence only.** A component may start only after all
  its prerequisites are complete; partial or overlapping dependencies and
  "either/or" prerequisites are not modelled.
* **Horizon effect.** Benefits stop at `horizon + benefit_tail_periods`.
  With a short tail, late components look worse than they are; choose the
  tail deliberately and test its effect.
* **Budget only.** The only resource constraint is capital per period. The
  budget is exogenous: revenue from completed components is not recycled
  into it.
* **Jobs are reported, not optimised.** The objective is NPV alone.
* **Scale.** The exact solver is exponential in the worst case and is meant
  for small instances (about a dozen components); `auto` switches to the
  heuristic above 14 components. Heuristic solutions carry no guarantee, and
  on larger problems their distance from the optimum is unknown.
* The example data are synthetic and illustrative only.

## Repository layout

```text
src/phasing/   model.py (input validation, value tables), evaluate.py (feasibility, NPV,
               reporting tables), exact.py (branch-and-bound), heuristic.py (greedy +
               local search), solver.py (front end, gap), report.py, cli.py
tests/         pytest suite, including brute-force checks of the exact solver
examples/      economic_zone.json (synthetic)
```

## Citation

See `CITATION.cff`.

## Licence

MIT. Copyright (c) 2026 MKA Shahinoor Rahman Jahid. See `LICENSE`.
