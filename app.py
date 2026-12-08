"""Sensitivity Lab: Streamlit-Oberfläche. Enthält keine Mathematik, nur Layout und Aufrufe.

Start:  streamlit run app.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import sensitivity as sa
import visualization as viz
from lp_model import Constraint, InputError, LPModel, SolveError, Variable
from optimizer import solve
from validation import validate

DATASETS = Path(__file__).parent / "datasets"
SENSES = ["<=", ">=", "="]

st.set_page_config(page_title="Sensitivity Lab", layout="wide")


# --------------------------------------------------------------------------- Hilfsfunktionen
def fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    if abs(v) < 1e-9:
        return "0"
    s = f"{v:,.2f}" if abs(v) >= 100 else f"{v:,.4g}"
    if "." in s and "e" not in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(",", "X").replace(".", ",").replace("X", ".")   # deutsches Zahlenformat


def load_example(path: Path) -> None:
    m = LPModel.load(path)
    names = [v.name for v in m.variables]
    st.session_state.sense = m.sense
    st.session_state.description = m.description
    st.session_state.vars_src = pd.DataFrame(
        [{"Name": v.name, "Zielkoeffizient": v.obj_coef, "Untergrenze": v.low, "Obergrenze": v.up} for v in m.variables])
    st.session_state.cons_src = pd.DataFrame(
        [{"Name": c.name, **{n: c.coefs.get(n, 0.0) for n in names}, "Relation": c.sense, "RHS": c.rhs}
         for c in m.constraints])
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
    set_delta(0.0)
    st.session_state.loaded_example = path


# Δ gibt es als Regler und als Zahlenfeld. Beide zeigen auf denselben Wert st.session_state.delta.
def set_delta(value: float) -> None:
    st.session_state.delta = float(value)
    st.session_state.delta_slider = float(value)
    st.session_state.delta_input = float(value)


def _from_slider() -> None:
    set_delta(st.session_state.delta_slider)


def _from_input() -> None:
    set_delta(st.session_state.delta_input)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_curve(model_json: str, target: str, kind: str, lo_d: float, hi_d: float, n: int = 121) -> pd.DataFrame:
    """Sensitivitätskurve zwischenspeichern: wird nur neu berechnet, wenn sich Modell oder Parameter ändern."""
    m = LPModel.from_dict(json.loads(model_json))
    return sa.curve(m, target, kind, np.linspace(lo_d, hi_d, n))


def model_from_editors(sense: str, vars_df: pd.DataFrame, cons_df: pd.DataFrame) -> LPModel:
    vars_df = vars_df.dropna(how="all")
    cons_df = cons_df.dropna(how="all")
    names = [str(n).strip() for n in vars_df["Name"]]
    variables = []
    for _, r in vars_df.iterrows():
        up = r["Obergrenze"]
        variables.append(Variable(
            name=str(r["Name"]).strip() if pd.notna(r["Name"]) else "",
            obj_coef=r["Zielkoeffizient"],
            low=0.0 if pd.isna(r["Untergrenze"]) else r["Untergrenze"],
            up=None if pd.isna(up) else up))
    constraints = []
    for _, r in cons_df.iterrows():
        constraints.append(Constraint(
            name=str(r["Name"]).strip() if pd.notna(r["Name"]) else "",
            coefs={n: (0.0 if pd.isna(r.get(n)) else r.get(n)) for n in names if n in cons_df.columns},
            sense=r["Relation"] if pd.notna(r["Relation"]) else "",
            rhs=r["RHS"]))
    return LPModel(name="Benutzermodell", sense=sense, variables=variables, constraints=constraints)


def _names(df: pd.DataFrame) -> list[str]:
    return [str(n).strip() if pd.notna(n) else "" for n in df["Name"]]


def sync_constraint_columns(old_vars: pd.DataFrame, vars_df: pd.DataFrame,
                            cons_df: pd.DataFrame) -> pd.DataFrame | None:
    """Passt die Spalten der Constraint-Tabelle an die (bearbeitete) Variablenliste an.

    Gibt None zurück, wenn nichts zu tun ist. Bei Umbenennung (gleiche Zeile, neuer Name) wandern die
    Koeffizienten mit, neue Variablen bekommen Koeffizient 0, gelöschte Spalten fallen weg.
    Bei doppelten Namen wird nichts geändert (die Validierung meldet den Fehler).
    """
    var_names = [n for n in _names(vars_df) if n]
    cons_vars = [c for c in cons_df.columns if c not in ("Name", "Relation", "RHS")]
    if cons_vars == var_names or len(set(var_names)) != len(var_names):
        return None
    old, new = _names(old_vars), _names(vars_df)
    renames = {}
    if len(old) == len(new):
        renames = {o: n for o, n in zip(old, new)
                   if o and n and o != n and o in cons_df.columns and n not in cons_df.columns}
    out = cons_df.rename(columns=renames).reindex(columns=["Name", *var_names, "Relation", "RHS"])
    out[var_names] = out[var_names].fillna(0.0)
    return out.reset_index(drop=True)


if "vars_src" not in st.session_state:
    load_example(DATASETS / "schokolade.json")

# --------------------------------------------------------------------------- Layout
st.markdown("### Sensitivity Lab · LP-Sensitivitätsanalyse")
left, mid, right = st.columns([1.1, 2.0, 1.3], gap="medium")

# ---------------- links: Model Editor
with left:
    examples = sorted(DATASETS.glob("*.json"))
    labels = {p: LPModel.load(p).name for p in examples}
    c1, c2 = st.columns([3, 1])
    loaded = st.session_state.get("loaded_example")
    choice = c1.selectbox("Beispiel", examples, format_func=lambda p: labels[p], label_visibility="collapsed",
                          index=examples.index(loaded) if loaded in examples else 0)
    if c2.button("Laden", width="stretch"):
        load_example(choice)
        st.rerun()
    if st.session_state.get("description"):
        st.caption(st.session_state.description)

    sense = st.radio("Ziel", ["max", "min"], horizontal=True, key="sense")
    ver = st.session_state.editor_version

    st.markdown("**Variablen**")
    vars_df = st.data_editor(
        st.session_state.vars_src, num_rows="dynamic", width="stretch", hide_index=True,
        key=f"vars_{ver}",
        column_config={"Name": st.column_config.TextColumn(required=True),
                       "Zielkoeffizient": st.column_config.NumberColumn(format="%.4g"),
                       "Untergrenze": st.column_config.NumberColumn(format="%.4g", help="leer = 0"),
                       "Obergrenze": st.column_config.NumberColumn(format="%.4g", help="leer = unbeschränkt")})
    var_names = [str(n).strip() for n in vars_df["Name"].dropna() if str(n).strip()]

    st.markdown("**Nebenbedingungen**")
    cons_src = st.session_state.cons_src
    cons_df = st.data_editor(
        cons_src, num_rows="dynamic", width="stretch", hide_index=True, key=f"cons_{ver}",
        column_config={"Name": st.column_config.TextColumn(required=True),
                       "Relation": st.column_config.SelectboxColumn(options=SENSES, required=True),
                       **{c: st.column_config.NumberColumn(format="%.4g")
                          for c in cons_src.columns if c not in ("Name", "Relation")}})

    # Wurden Variablen hinzugefügt, gelöscht oder umbenannt, bekommt die Constraint-Tabelle neue Spalten.
    # Dazu werden BEIDE bearbeiteten Tabellen gesichert, bevor die Editoren neu aufgebaut werden.
    # So gehen keine Eingaben verloren, und nach dem einen Rerun stimmen die Spalten (keine Rerun-Schleife).
    new_cons = sync_constraint_columns(st.session_state.vars_src, vars_df, cons_df)
    if new_cons is not None:
        st.session_state.vars_src = vars_df.reset_index(drop=True)
        st.session_state.cons_src = new_cons
        st.session_state.editor_version += 1
        st.rerun()

# ---------------- Baseline lösen (bei jeder Eingabe neu)
error, warnings, base, rng, model, rng_error = None, [], None, None, None, None
try:
    model = model_from_editors(sense, vars_df, cons_df)
    warnings = validate(model)
    base = solve(model, check=False)
except InputError as e:
    error = f"**Eingabefehler** ({e.field}): {e}" if e.field else f"**Eingabefehler:** {e}"
except SolveError as e:
    error = f"**{e.status}:** {e}"
except Exception as e:  # letzte Absicherung: nie einen Traceback zeigen
    error = f"Unerwarteter Fehler beim Lösen: {e}"
if base is not None:
    # Getrennt abgesichert: Wenn nur die Intervalle fehlschlagen, funktioniert der Rest der App weiter.
    try:
        rng = sa.ranges(model)
    except Exception as e:
        rng, rng_error = None, f"Gültigkeitsintervalle konnten nicht berechnet werden ({e}). Neu-Lösen funktioniert weiterhin."

# ---------------- links unten: Sensitivity-Steuerung
scen, target, kind, delta = None, None, None, 0.0
with left:
    st.divider()
    st.markdown("**Sensitivity**")
    if base is None:
        st.info("Erst ein lösbares Modell eingeben.")
    else:
        params = {f"rechte Seite von {c.name}": ("rhs", c.name) for c in model.constraints}
        params |= {f"Zielkoeffizient von {v.name}": ("obj", v.name) for v in model.variables}
        kind, target = params[st.selectbox("Parameter", list(params))]
        if st.session_state.get("param") != (kind, target):
            st.session_state.param = (kind, target)
            set_delta(0.0)
        lo_d, hi_d = sa.default_delta_range(model, rng, target, kind)
        delta = float(st.session_state.get("delta", 0.0))
        # Regler-Bereich erweitern, falls per Zahlenfeld ein Wert außerhalb eingegeben wurde
        lo_d, hi_d = min(lo_d, delta), max(hi_d, delta)
        st.session_state.delta_slider = delta
        st.session_state.delta_input = delta
        st.slider("Δ (Regler)", float(lo_d), float(hi_d), key="delta_slider",
                  step=float((hi_d - lo_d) / 400) or 1.0, on_change=_from_slider)
        st.number_input("Δ (exakt)", key="delta_input", format="%.6g", on_change=_from_input)
        st.button("Reset to baseline", on_click=set_delta, args=(0.0,), width="stretch")
        scen = sa.scenario(model, base, rng, target, kind, delta)

# ---------------- Mitte: Graph
with mid:
    if error:
        st.error(error)
    if rng_error:
        st.warning(rng_error)
    for w in warnings:
        st.warning(w)
    if base is not None and sa.is_degenerate(model, base):
        st.warning("Die optimale Lösung ist degeneriert (mehr aktive Restriktionen als Variablen). "
                   "Schattenpreise und Gültigkeitsintervalle sind dann nicht eindeutig. "
                   "Maßgeblich ist der Vergleich mit dem Neu-Lösen.")
    if base is not None:
        two_d = len(model.variables) == 2
        view = st.radio("Ansicht", ["Lösungsraum", "Sensitivitätskurve"] if two_d else ["Sensitivitätskurve"],
                        horizontal=True, label_visibility="collapsed")
        if view == "Lösungsraum":
            m_new = sa.apply_delta(model, target, kind, delta) if delta else None
            new = scen.new if (scen and delta) else None
            st.plotly_chart(viz.feasible_region_plot(model, base, m_new, new), width="stretch")
        else:
            lo_d, hi_d = sa.default_delta_range(model, rng, target, kind)
            lo_d, hi_d = min(lo_d, delta), max(hi_d, delta)
            df = cached_curve(json.dumps(model.to_dict(), sort_keys=True), target, kind, lo_d, hi_d)
            cur = sa.current_value(model, target, kind)
            lo, hi = sa.interval(rng, target, kind) if rng is not None else (None, None)
            label = f"rechte Seite {target}" if kind == "rhs" else f"Zielkoeffizient {target}"
            st.plotly_chart(viz.curve_plot(df, label, cur + delta, cur, lo, hi, base.objective,
                                           scen.new.objective if scen.new else None), width="stretch")
        g1, g2 = st.columns(2)
        g1.plotly_chart(viz.objective_change_plot(base.objective, scen.new.objective if scen.new else None,
                                                  scen.dz_predicted), width="stretch")
        g2.plotly_chart(viz.bars_plot(base, scen.new), width="stretch")

# ---------------- rechts: Results
with right:
    if base is not None:
        st.metric("Baseline z*", fmt(base.objective))
        if scen.new is not None:
            st.metric("Szenario z*", fmt(scen.new.objective), delta=fmt(scen.dz_actual))
            st.caption(f"Prognose (Sensitivitätsanalyse): Δz = {fmt(scen.dz_predicted)} · "
                       f"neu gelöst: Δz = {fmt(scen.dz_actual)}")
            gap = fmt(scen.dz_actual - scen.dz_predicted)
            if scen.in_range is True and scen.prediction_matches:
                st.success("Δ liegt im Gültigkeitsintervall: Die optimale Basis bleibt gleich, "
                           "Prognose und Neu-Lösen stimmen überein.")
            elif scen.in_range is True:
                st.warning(f"Δ liegt im Gültigkeitsintervall, trotzdem weicht die Prognose ab (um {gap}). "
                           "Grund ist meist eine degenerierte Lösung: Der Schattenpreis gilt dann nur in eine Richtung.")
            elif scen.in_range is False and scen.prediction_matches:
                st.info("Δ liegt außerhalb des Gültigkeitsintervalls, die Prognose stimmt hier aber trotzdem. "
                        "Das kann z. B. bei Degeneration oder mehreren optimalen Lösungen passieren. "
                        "Garantiert ist es außerhalb des Intervalls nicht.")
            elif scen.in_range is False:
                st.warning(f"Δ liegt außerhalb des Gültigkeitsintervalls und die Prognose weicht ab (um {gap}). "
                           "Die optimale Basis hat sich geändert, nur das Neu-Lösen liefert das richtige Ergebnis.")
            else:
                st.info("Ohne Gültigkeitsintervall kann nicht beurteilt werden, ob die Prognose gilt. "
                        "Maßgeblich ist das neu gelöste Ergebnis.")
        else:
            st.error(f"Mit diesem Δ ist das Modell nicht lösbar. {scen.error}")

        if rng is not None:
            lo, hi = sa.interval(rng, target, kind)
            if kind == "rhs":
                st.info(f"Eine Einheit mehr von **{target}** ändert z* um **{fmt(base.shadow_prices[target])}**. "
                        f"Das gilt, solange {target} zwischen {fmt(lo)} und {fmt(hi)} liegt.")
            else:
                st.info(f"Die optimale Lösung bleibt gleich, solange der Zielkoeffizient von **{target}** "
                        f"zwischen {fmt(lo)} und {fmt(hi)} liegt.")

        def iv(lo, hi):
            return f"[{fmt(lo)}; {fmt(hi)}]"

        new = scen.new
        st.markdown("**Variablen**")
        st.dataframe(pd.DataFrame({
            "Baseline": {n: fmt(v) for n, v in base.values.items()},
            "Szenario": {n: fmt(new.values[n]) if new else "–" for n in base.values},
            "red. Kosten": {n: fmt(v) for n, v in base.reduced_costs.items()},
            "Intervall c": {n: iv(rng.cost_lo[n], rng.cost_hi[n]) if rng else "–" for n in base.values},
        }), width="stretch")
        st.markdown("**Nebenbedingungen** (Baseline → Szenario)")
        st.dataframe(pd.DataFrame({
            "Schattenpreis": {n: fmt(v) for n, v in base.shadow_prices.items()},
            "SP Szenario": {n: fmt(new.shadow_prices[n]) if new else "–" for n in base.shadow_prices},
            "Slack": {n: fmt(v) for n, v in base.slack.items()},
            "Slack Szenario": {n: fmt(new.slack[n]) if new else "–" for n in base.slack},
            "binding": {n: ("ja" if b else "nein") + (f" → {'ja' if new.binding()[n] else 'nein'}" if new else "")
                        for n, b in base.binding().items()},
            "Intervall b": {n: iv(rng.rhs_lo[n], rng.rhs_hi[n]) if rng else "–" for n in base.slack},
        }), width="stretch")
        st.download_button("Modell als JSON", json.dumps(model.to_dict(), indent=2, ensure_ascii=False),
                           file_name="modell.json", width="stretch")
