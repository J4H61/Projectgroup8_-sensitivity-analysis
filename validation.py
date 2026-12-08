"""Eingabeprüfung (F10). Wirft InputError bei Fehlern, gibt Warnungen als Liste zurück."""
from __future__ import annotations

import math
import re

from lp_model import InputError, LPModel

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SENSES = {"<=", ">=", "="}


def _num(x, field: str) -> float:
    try:
        val = float(x)
    except (TypeError, ValueError):
        raise InputError(f"'{x}' ist keine Zahl.", field)
    if math.isnan(val) or math.isinf(val):
        raise InputError("Wert darf nicht leer, NaN oder unendlich sein.", field)
    return val


def validate(m: LPModel) -> list[str]:
    """Prüft das Modell. Normalisiert Zahlen in-place. Gibt Warnungen zurück."""
    warnings: list[str] = []

    if m.sense not in ("max", "min"):
        raise InputError("Ziel muss 'max' oder 'min' sein.", "sense")
    if not m.variables:
        raise InputError("Das Modell braucht mindestens eine Entscheidungsvariable.", "variables")
    if not m.constraints:
        raise InputError("Das Modell braucht mindestens eine Nebenbedingung.", "constraints")

    # Variablen
    seen: set[str] = set()
    for v in m.variables:
        f = f"Variable '{v.name}'"
        if not isinstance(v.name, str) or not NAME_RE.match(v.name):
            raise InputError(f"Ungültiger Variablenname '{v.name}' (nur Buchstaben, Ziffern, _).", f)
        if v.name in seen:
            raise InputError(f"Variablenname '{v.name}' kommt doppelt vor.", f)
        seen.add(v.name)
        v.obj_coef = _num(v.obj_coef, f + " / Zielkoeffizient")
        v.low = _num(v.low, f + " / Untergrenze") if v.low is not None else 0.0
        if v.up is not None and not (isinstance(v.up, float) and math.isnan(v.up)):
            v.up = _num(v.up, f + " / Obergrenze")
            if v.low > v.up:
                raise InputError(f"Untergrenze ({v.low}) ist größer als Obergrenze ({v.up}).", f)
        else:
            v.up = None
    if all(v.obj_coef == 0 for v in m.variables):
        warnings.append("Alle Zielkoeffizienten sind 0: jede zulässige Lösung ist optimal.")

    # Constraints
    cseen: set[str] = set()
    for c in m.constraints:
        f = f"Constraint '{c.name}'"
        if not isinstance(c.name, str) or not NAME_RE.match(c.name):
            raise InputError(f"Ungültiger Constraint-Name '{c.name}'.", f)
        if c.name in cseen:
            raise InputError(f"Constraint-Name '{c.name}' kommt doppelt vor.", f)
        if c.name in seen:
            raise InputError(f"'{c.name}' ist schon ein Variablenname.", f)
        cseen.add(c.name)
        if c.sense not in SENSES:
            raise InputError(f"Relation '{c.sense}' ist ungültig (erlaubt: <=, >=, =).", f)
        c.rhs = _num(c.rhs, f + " / rechte Seite")
        for n in list(c.coefs):
            if n not in seen:
                raise InputError(f"Unbekannte Variable '{n}'.", f)
            c.coefs[n] = _num(c.coefs[n], f"{f} / Koeffizient {n}")
        if all(a == 0 for a in c.coefs.values()):
            ok = (c.sense == "<=" and 0 <= c.rhs) or (c.sense == ">=" and 0 >= c.rhs) or (c.sense == "=" and c.rhs == 0)
            if not ok:
                raise InputError("Alle Koeffizienten sind 0, die Bedingung ist nie erfüllbar.", f)
            warnings.append(f"{f} hat nur Koeffizienten 0 und ist wirkungslos.")
    return warnings
