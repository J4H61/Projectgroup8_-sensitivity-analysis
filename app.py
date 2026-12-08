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
    st.session_state.delta = 0.0
    st.session_state.loaded_example = path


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


if "vars_src" not in st.session_state:
    load_example(DATASETS / "schokolade.json")

# --------------------------------------------------------------------------- Layout
st.markdown("### Sensitivity Lab · LP-Sensitivitätsanalyse")
left, mid, right = st.columns([1.1, 2.0, 1.3], gap="medium")

# ---------------- links: Model Editor + Sensitivity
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
        column_config={"Zielkoeffizient": st.column_config.NumberColumn(format="%.4g"),
                       "Untergrenze": st.column_config.NumberColumn(format="%.4g"),
                       "Obergrenze": st.column_config.NumberColumn(format="%.4g", help="leer = unbeschränkt")})

    # Constraint-Tabelle an die aktuellen Variablennamen anpassen
    var_names = [str(n).strip() for n in vars_df["Name"].dropna()]
    cons_src = st.session_state.cons_src
    if [c for c in cons_src.columns if c not in ("Name", "Relation", "RHS")] != var_names:
        cons_src = cons_src.reindex(columns=["Name", *var_names, "Relation", "RHS"]).fillna({n: 0.0 for n in var_names})
        st.session_state.cons_src = cons_src
        st.session_state.editor_version += 1
        st.rerun()

    st.markdown("**Nebenbedingungen**")
    cons_df = st.data_editor(
        cons_src, num_rows="dynamic", width="stretch", hide_index=True, key=f"cons_{ver}",
        column_config={"Relation": st.column_config.SelectboxColumn(options=SENSES, required=True),
                       **{n: st.column_config.NumberColumn(format="%.4g") for n in var_names},
                       "RHS": st.column_config.NumberColumn(format="%.4g")})

# ---------------- Baseline lösen (bei jeder Eingabe neu)
error, warnings, base, rng, model = None, [], None, None, None
try:
    model = model_from_editors(sense, vars_df, cons_df)
    warnings = validate(model)
    base = solve(model, check=False)
    rng = sa.ranges(model)
except InputError as e:
    error = f"**Eingabefehler** ({e.field}): {e}" if e.field else f"**Eingabefehler:** {e}"
except SolveError as e:
    error = f"**{e.status}:** {e}"
except Exception as e:  # letzte Absicherung: nie einen Traceback zeigen
    error = f"Unerwarteter Fehler: {e}"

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
        lo_d, hi_d = sa.default_delta_range(model, rng, target, kind)
        if st.session_state.get("param") != (kind, target):
            st.session_state.param = (kind, target)
            st.session_state.delta = 0.0
        st.session_state.delta = float(min(max(st.session_state.get("delta", 0.0), lo_d), hi_d))
        delta = st.slider("Δ", float(lo_d), float(hi_d), key="delta", step=float((hi_d - lo_d) / 400) or 1.0)
        st.button("Reset to baseline", on_click=lambda: st.session_state.update(delta=0.0), width="stretch")
        scen = sa.scenario(model, base, rng, target, kind, delta)

# ---------------- Mitte: Graph
with mid:
    if error:
        st.error(error)
    for w in warnings:
        st.warning(w)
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
            df = sa.curve(model, target, kind, np.linspace(lo_d, hi_d, 121))
            cur = sa.current_value(model, target, kind)
            lo, hi = (rng.rhs_lo[target], rng.rhs_hi[target]) if kind == "rhs" else (rng.cost_lo[target], rng.cost_hi[target])
            label = f"rechte Seite {target}" if kind == "rhs" else f"Zielkoeffizient {target}"
            st.plotly_chart(viz.curve_plot(df, label, cur + delta, cur, lo, hi, base.objective), width="stretch")
        st.plotly_chart(viz.bars_plot(base, scen.new if scen else None), width="stretch")

# ---------------- rechts: Results
with right:
    if base is not None:
        st.metric("Baseline z*", fmt(base.objective))
        if scen is not None and scen.new is not None:
            st.metric("Szenario z*", fmt(scen.new.objective), delta=fmt(scen.dz_actual))
            st.caption(f"Prognose (Sensitivitätsanalyse): Δz = {fmt(scen.dz_predicted)}")
            if scen.in_range:
                st.success("Δ liegt im Gültigkeitsintervall: Basis bleibt gleich, Prognose ist exakt.")
            else:
                st.warning("Δ liegt außerhalb des Gültigkeitsintervalls: Basiswechsel, Prognose stimmt nicht mehr.")
        elif scen is not None:
            st.error(f"Mit diesem Δ ist das Modell nicht lösbar. {scen.error}")

        if scen is not None and kind == "rhs":
            sp = base.shadow_prices[target]
            st.info(f"Eine Einheit mehr von **{target}** ändert z* um **{fmt(sp)}**. "
                    f"Das gilt, solange {target} zwischen {fmt(rng.rhs_lo[target])} und {fmt(rng.rhs_hi[target])} liegt.")
        elif scen is not None:
            st.info(f"Die optimale Lösung bleibt gleich, solange der Zielkoeffizient von **{target}** zwischen "
                    f"{fmt(rng.cost_lo[target])} und {fmt(rng.cost_hi[target])} liegt.")

        st.markdown("**Variablen**")
        st.dataframe(pd.DataFrame({
            "Baseline": {n: fmt(v) for n, v in base.values.items()},
            "Szenario": {n: fmt(scen.new.values[n]) if scen and scen.new else "–" for n in base.values},
            "red. Kosten": {n: fmt(v) for n, v in base.reduced_costs.items()},
            "Intervall c": {n: f"[{fmt(rng.cost_lo[n])}; {fmt(rng.cost_hi[n])}]" for n in base.values},
        }), width="stretch")
        st.markdown("**Nebenbedingungen**")
        st.dataframe(pd.DataFrame({
            "Schattenpreis": {n: fmt(v) for n, v in base.shadow_prices.items()},
            "Slack": {n: fmt(v) for n, v in base.slack.items()},
            "binding": {n: "ja" if b else "nein" for n, b in base.binding().items()},
            "Intervall b": {n: f"[{fmt(rng.rhs_lo[n])}; {fmt(rng.rhs_hi[n])}]" for n in base.slack},
        }), width="stretch")
        if model is not None:
            st.download_button("Modell als JSON", json.dumps(model.to_dict(), indent=2, ensure_ascii=False),
                               file_name="modell.json", width="stretch")
