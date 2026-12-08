"""Optimisation Engine: LPModel -> PuLP + HiGHS -> Solution (Stil wie Übung 8.1)."""
from __future__ import annotations

import pulp

from lp_model import LPModel, SolveError, Solution
from validation import validate

STATUS_TEXT = {
    "Infeasible": "Das Modell ist unzulässig: Es gibt keinen Punkt, der alle Nebenbedingungen erfüllt.",
    "Unbounded": "Das Modell ist unbeschränkt: Der Zielwert kann beliebig gut werden. Fehlt eine Kapazitätsgrenze?",
    "Not Solved": "Der Solver hat das Modell nicht gelöst.",
    "Undefined": "Der Solver konnte keinen eindeutigen Status bestimmen (oft unzulässig oder unbeschränkt).",
}


def build(m: LPModel) -> tuple[pulp.LpProblem, dict[str, pulp.LpVariable]]:
    model = pulp.LpProblem(m.name.replace(" ", "_") or "LP",
                           pulp.LpMaximize if m.sense == "max" else pulp.LpMinimize)
    x = {v.name: model.add_variable(name=v.name, lowBound=v.low, upBound=v.up)
         for v in m.variables}
    for c in m.constraints:
        expr = pulp.lpSum(a * x[n] for n, a in c.coefs.items())
        if c.sense == "<=":
            model += expr <= c.rhs, c.name
        elif c.sense == ">=":
            model += expr >= c.rhs, c.name
        else:
            model += expr == c.rhs, c.name
    model += pulp.lpSum(v.obj_coef * x[v.name] for v in m.variables)
    return model, x


def _constraints(model: pulp.LpProblem):
    cons = model.constraints
    return cons() if callable(cons) else list(cons.values())   # neue + alte PuLP-API


def solve(m: LPModel, check: bool = True) -> Solution:
    if check:
        validate(m)
    model, x = build(m)
    try:
        stats = model.solve(pulp.HiGHS(msg=False))   # PuLP >= 4: gibt LpSolveStats zurück
    except pulp.PulpError as e:
        raise SolveError("Error", f"Solverfehler: {e}")
    status = stats.status_str
    if status != "Optimal":
        raise SolveError(status, STATUS_TEXT.get(status, f"Status: {status}"))
    cons = _constraints(model)
    return Solution(
        status=status,
        objective=float(pulp.value(model.objective) or 0.0),
        values={n: float(v.value() or 0.0) for n, v in x.items()},
        reduced_costs={n: float(v.dj or 0.0) for n, v in x.items()},
        slack={c.name: float(c.slack or 0.0) for c in cons},
        shadow_prices={c.name: float(c.pi or 0.0) for c in cons},
    )
