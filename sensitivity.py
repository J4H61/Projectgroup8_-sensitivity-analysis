"""Sensitivitätsanalyse: Gültigkeitsintervalle (highspy), Szenario mit Δ, Sensitivitätskurve."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import highspy
import numpy as np
import pandas as pd

from lp_model import InputError, LPModel, SolveError, Solution
from optimizer import solve

INF = highspy.kHighsInf


# --------------------------------------------------------------------------- Intervalle (F16)
@dataclass
class Ranges:
    cost_lo: dict[str, float]   # Zielkoeffizient c_j: optimale Ecke bleibt gleich in [lo, hi]
    cost_hi: dict[str, float]
    rhs_lo: dict[str, float]    # rechte Seite b_i: Schattenpreis bleibt gültig in [lo, hi]
    rhs_hi: dict[str, float]


def _clean(v: float) -> float:
    return math.inf if v >= INF else -math.inf if v <= -INF else float(v)


def ranges(m: LPModel) -> Ranges:
    """Baut das LP direkt in highspy nach und liest getRanging() aus.

    Die Zielrichtung wird an HiGHS übergeben (kein Vorzeichen-Trick nötig).
    """
    names = [v.name for v in m.variables]
    idx = {n: j for j, n in enumerate(names)}
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.addVars(len(names),
              np.array([v.low for v in m.variables], dtype=float),
              np.array([INF if v.up is None else v.up for v in m.variables], dtype=float))
    h.changeColsCost(len(names), np.arange(len(names), dtype=np.int32),
                     np.array([v.obj_coef for v in m.variables], dtype=float))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize if m.sense == "max" else highspy.ObjSense.kMinimize)
    for c in m.constraints:
        lo = -INF if c.sense == "<=" else c.rhs
        hi = INF if c.sense == ">=" else c.rhs
        cols = np.array([idx[n] for n in c.coefs], dtype=np.int32)
        h.addRow(lo, hi, len(cols), cols, np.array(list(c.coefs.values()), dtype=float))
    h.run()
    status, r = h.getRanging()
    if status != highspy.HighsStatus.kOk:
        raise SolveError("Error", "Gültigkeitsintervalle konnten nicht berechnet werden.")
    activity = h.getSolution().row_value
    rhs_lo, rhs_hi = {}, {}
    for i, c in enumerate(m.constraints):
        if c.sense != "=" and abs(c.rhs - activity[i]) > 1e-7:
            # Nicht bindend: Schattenpreis 0 gilt, solange b_i die Aktivität nicht unterschreitet
            # (bei <=) bzw. überschreitet (bei >=). HiGHS liefert für diesen Fall andere Werte.
            rhs_lo[c.name], rhs_hi[c.name] = (activity[i], math.inf) if c.sense == "<=" else (-math.inf, activity[i])
        else:
            rhs_lo[c.name] = _clean(r.row_bound_dn.value_[i])
            rhs_hi[c.name] = _clean(r.row_bound_up.value_[i])
    return Ranges(
        cost_lo={n: _clean(r.col_cost_dn.value_[j]) for j, n in enumerate(names)},
        cost_hi={n: _clean(r.col_cost_up.value_[j]) for j, n in enumerate(names)},
        rhs_lo=rhs_lo,
        rhs_hi=rhs_hi,
    )


# --------------------------------------------------------------------------- Szenario (F05-F07)
def current_value(m: LPModel, target: str, kind: str) -> float:
    if kind == "obj":
        return m.var(target).obj_coef
    if kind == "rhs":
        return m.con(target).rhs
    raise InputError(f"Unbekannte Art der Änderung '{kind}' (erlaubt: obj, rhs).", "kind")


def apply_delta(m: LPModel, target: str, kind: str, delta: float) -> LPModel:
    """Kopie des Modells mit c_j + Δ (kind='obj') bzw. b_i + Δ (kind='rhs')."""
    m2 = copy.deepcopy(m)
    try:
        if kind == "obj":
            m2.var(target).obj_coef += delta
        elif kind == "rhs":
            m2.con(target).rhs += delta
        else:
            raise InputError(f"Unbekannte Art der Änderung '{kind}'.", "kind")
    except StopIteration:
        raise InputError(f"'{target}' gibt es im Modell nicht.", "target")
    return m2


@dataclass
class Scenario:
    new: Solution | None        # None, wenn das geänderte LP nicht lösbar ist
    error: str | None           # Erklärung, falls nicht lösbar
    dz_actual: float | None     # tatsächliche Änderung (neu gelöst)
    dz_predicted: float         # Prognose aus der Sensitivitätsanalyse
    in_range: bool | None       # Δ innerhalb des Gültigkeitsintervalls? None = Intervall unbekannt
    dx: dict[str, float]        # Änderung der Variablenwerte

    @property
    def prediction_matches(self) -> bool | None:
        """Stimmt die Prognose mit dem neu gelösten Ergebnis überein (relative Toleranz)?"""
        if self.dz_actual is None:
            return None
        return abs(self.dz_actual - self.dz_predicted) <= 1e-6 * (1 + abs(self.dz_actual))


def is_degenerate(m: LPModel, base: Solution, tol: float = 1e-7) -> bool:
    """Primal degeneriert: mehr aktive Restriktionen (bindende Constraints + Variablen an Schranken)
    als Variablen. Dann sind Schattenpreise nur einseitig gültig und die Intervalle können täuschen."""
    active = sum(1 for c in m.constraints if abs(base.slack[c.name]) <= tol)
    for v in m.variables:
        x = base.values[v.name]
        active += abs(x - v.low) <= tol or (v.up is not None and abs(x - v.up) <= tol)
    return active > len(m.variables)


def in_interval(m: LPModel, rng: Ranges | None, target: str, kind: str, delta: float) -> bool | None:
    if rng is None:
        return None
    value = current_value(m, target, kind) + delta
    lo, hi = interval(rng, target, kind)
    return lo - 1e-9 <= value <= hi + 1e-9


def interval(rng: Ranges, target: str, kind: str) -> tuple[float, float]:
    return (rng.rhs_lo[target], rng.rhs_hi[target]) if kind == "rhs" else (rng.cost_lo[target], rng.cost_hi[target])


def scenario(m: LPModel, base: Solution, rng: Ranges | None, target: str, kind: str, delta: float) -> Scenario:
    """Wendet Δ an, löst neu und vergleicht mit der Prognose.

    Prognose: Schattenpreis × Δ (rechte Seite) bzw. x_j* × Δ (Zielkoeffizient). Sie ist innerhalb des
    Gültigkeitsintervalls exakt. Außerhalb ist sie nicht mehr garantiert, kann aber zufällig noch stimmen
    (z. B. bei Degeneration oder mehreren optimalen Lösungen). Deshalb wird immer zusätzlich neu gelöst.
    """
    predicted = (base.shadow_prices[target] if kind == "rhs" else base.values[target]) * delta
    in_range = in_interval(m, rng, target, kind, delta)
    try:
        new = solve(apply_delta(m, target, kind, delta), check=False)
    except SolveError as e:
        return Scenario(None, str(e), None, predicted, in_range, {})
    return Scenario(
        new=new, error=None,
        dz_actual=new.objective - base.objective,
        dz_predicted=predicted, in_range=in_range,
        dx={n: new.values[n] - base.values[n] for n in base.values},
    )


# --------------------------------------------------------------------------- Sensitivitätskurve (F15)
def curve(m: LPModel, target: str, kind: str, deltas) -> pd.DataFrame:
    """Löst für jedes Δ neu. Nicht lösbare Punkte bekommen objective = NaN."""
    base_value = current_value(m, target, kind)
    rows = []
    for d in deltas:
        row = {"delta": float(d), "value": base_value + float(d)}
        try:
            sol = solve(apply_delta(m, target, kind, float(d)), check=False)
            row["objective"] = sol.objective
            row.update({f"x_{n}": val for n, val in sol.values.items()})
        except SolveError:
            row["objective"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def default_delta_range(m: LPModel, rng: Ranges | None, target: str, kind: str) -> tuple[float, float]:
    """Sinnvoller Reglerbereich: etwas über beide Intervallgrenzen hinaus."""
    v = current_value(m, target, kind)
    span = max(abs(v), 1.0)
    lo, hi = interval(rng, target, kind) if rng is not None else (-math.inf, math.inf)
    lo_d = (lo - v) if math.isfinite(lo) else -span
    hi_d = (hi - v) if math.isfinite(hi) else span
    pad = 0.5 * max(hi_d - lo_d, span * 0.2)
    return float(lo_d - pad), float(hi_d + pad)
