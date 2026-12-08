"""Gemeinsames Datenmodell (Phase 1). Alle Module tauschen nur diese Klassen aus."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Variable:
    name: str
    obj_coef: float            # c_j
    low: float = 0.0           # Untergrenze
    up: float | None = None    # Obergrenze (None = unbeschränkt)


@dataclass
class Constraint:
    name: str
    coefs: dict[str, float]    # {"white": 0.5, "dark": 1}
    sense: str                 # "<=", ">=", "="
    rhs: float                 # b_i


@dataclass
class LPModel:
    name: str
    sense: str                 # "max" oder "min"
    variables: list[Variable]
    constraints: list[Constraint]
    description: str = ""

    def var(self, name: str) -> Variable:
        return next(v for v in self.variables if v.name == name)

    def con(self, name: str) -> Constraint:
        return next(c for c in self.constraints if c.name == name)

    # ---------- JSON ----------
    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "LPModel":
        return LPModel(
            name=d.get("name", "LP"),
            sense=d.get("sense", "max"),
            variables=[Variable(**v) for v in d.get("variables", [])],
            constraints=[Constraint(**c) for c in d.get("constraints", [])],
            description=d.get("description", ""),
        )

    @staticmethod
    def load(path: str | Path) -> "LPModel":
        with open(path, encoding="utf-8") as f:
            return LPModel.from_dict(json.load(f))


@dataclass
class Solution:
    status: str
    objective: float
    values: dict[str, float]
    reduced_costs: dict[str, float]
    slack: dict[str, float]
    shadow_prices: dict[str, float]

    def binding(self, tol: float = 1e-7) -> dict[str, bool]:
        return {n: abs(s) <= tol for n, s in self.slack.items()}


class InputError(ValueError):
    """Ungültige Benutzereingabe. `field` sagt, wo der Fehler liegt."""

    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.field = field


class SolveError(RuntimeError):
    """Solver hat keine optimale Lösung gefunden (infeasible, unbounded, ...)."""

    def __init__(self, status: str, message: str | None = None):
        super().__init__(message or status)
        self.status = status
