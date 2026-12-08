"""Plotly-Figuren: Lösungsraum (2 Variablen), Sensitivitätskurve, Balken alt/neu."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from lp_model import LPModel, Solution

BASE = "#257de0"         # Baseline (blau)
SCEN = "#f47230"         # Szenario (orange)
REGION = "rgba(37,125,224,0.12)"
REGION_NEW = "rgba(244,114,48,0.12)"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _layout(fig: go.Figure, xtitle: str, ytitle: str) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=560, margin=dict(l=60, r=20, t=30, b=60),
        font=dict(color=INK), hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zerolinecolor=MUTED)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zerolinecolor=MUTED)
    return fig


# --------------------------------------------------------------------------- Lösungsraum
def _halfplanes(m: LPModel, box: float):
    """Alle Restriktionen als a·x <= b (inkl. Schranken und Zeichenbox)."""
    x, y = (v.name for v in m.variables)
    hp = []
    for c in m.constraints:
        a = np.array([c.coefs.get(x, 0.0), c.coefs.get(y, 0.0)])
        if c.sense in ("<=", "="):
            hp.append((a, c.rhs))
        if c.sense in (">=", "="):
            hp.append((-a, -c.rhs))
    for j, v in enumerate(m.variables):
        e = np.eye(2)[j]
        hp.append((-e, -v.low))
        hp.append((e, v.up if v.up is not None else box))
    return hp


def feasible_polygon(m: LPModel, box: float) -> np.ndarray:
    hp = _halfplanes(m, box)
    pts = []
    for (a1, b1), (a2, b2) in itertools.combinations(hp, 2):
        A = np.vstack([a1, a2])
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        p = np.linalg.solve(A, [b1, b2])
        if all(a @ p <= b + 1e-7 * (1 + abs(b)) for a, b in hp):
            pts.append(p)
    if not pts:
        return np.empty((0, 2))
    pts = np.unique(np.round(np.array(pts), 9), axis=0)
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    return pts[order]


def _box(m: LPModel, sols: list[Solution]) -> float:
    """Zeichenbereich: zulässiger Bereich + Optimum mit etwas Rand."""
    intercepts = [abs(c.rhs / a) for c in m.constraints for a in c.coefs.values() if a]
    big = 10 * max(intercepts + [1.0])
    poly = feasible_polygon(m, big)
    pts = [abs(s.values[v.name]) for s in sols for v in m.variables]
    if len(poly) and poly.max() < big * 0.999:        # beschränkter Bereich
        pts += list(np.abs(poly).ravel())
    else:                                             # unbeschränkt: an Achsenabschnitten orientieren
        pts += intercepts
    return 1.25 * max(pts + [1.0])


def _constraint_lines(fig, m: LPModel, lim: float, color: str, dash: str, show_names: bool):
    x, y = (v.name for v in m.variables)
    t = np.array([0.0, lim])
    for c in m.constraints:
        a, b = c.coefs.get(x, 0.0), c.coefs.get(y, 0.0)
        if abs(b) > 1e-12:
            xs, ys = t, (c.rhs - a * t) / b
        elif abs(a) > 1e-12:
            xs, ys = np.array([c.rhs / a] * 2), t
        else:
            continue
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", line=dict(color=color, width=1.5, dash=dash),
            name=c.name, showlegend=False, hovertemplate=f"{c.name}: {a:g}·{x} + {b:g}·{y} {c.sense} {c.rhs:g}<extra></extra>"))
        if show_names:
            # Name in die Mitte des sichtbaren Linienstücks setzen
            tt = np.linspace(0, lim, 401)
            if abs(b) > 1e-12:
                px, py = tt, (c.rhs - a * tt) / b
            else:
                px, py = np.full_like(tt, c.rhs / a), tt
            ok = (px >= 0) & (px <= lim) & (py >= 0) & (py <= lim)
            if ok.any():
                k = np.flatnonzero(ok)[int(ok.sum() * 0.7)]
                fig.add_annotation(x=px[k], y=py[k], text=c.name, showarrow=False,
                                   font=dict(color=MUTED, size=12), bgcolor="rgba(255,255,255,0.8)")


def _iso_line(fig, m: LPModel, sol: Solution, lim: float, color: str, name: str):
    x, y = (v.name for v in m.variables)
    cx, cy = m.var(x).obj_coef, m.var(y).obj_coef
    t = np.array([0.0, lim])
    if abs(cy) > 1e-12:
        xs, ys = t, (sol.objective - cx * t) / cy
    elif abs(cx) > 1e-12:
        xs, ys = np.array([sol.objective / cx] * 2), t
    else:
        return
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2, dash="dot"),
                             name=name, hovertemplate=f"{name}: z = {sol.objective:,.4g}<extra></extra>"))


def feasible_region_plot(m: LPModel, base: Solution,
                         m_new: LPModel | None = None, new: Solution | None = None) -> go.Figure:
    """Zulässiger Bereich, Constraints, Isogewinnlinie, optimale Ecke (nur für 2 Variablen)."""
    if len(m.variables) != 2:
        raise ValueError("Lösungsraum-Graph gibt es nur für genau 2 Variablen.")
    x, y = (v.name for v in m.variables)
    lim = _box(m, [base])
    if m_new is not None:
        lim = max(lim, _box(m_new, [new] if new else []))
    fig = go.Figure()

    poly = feasible_polygon(m, lim)
    if len(poly):
        fig.add_trace(go.Scatter(x=np.append(poly[:, 0], poly[0, 0]), y=np.append(poly[:, 1], poly[0, 1]),
                                 fill="toself", fillcolor=REGION, mode="lines", line=dict(color=BASE, width=0),
                                 name="zulässiger Bereich", hoverinfo="skip"))
    _constraint_lines(fig, m, lim, MUTED, "solid", show_names=True)
    _iso_line(fig, m, base, lim, BASE, "Zielfunktion (Baseline)")

    if m_new is not None:
        poly2 = feasible_polygon(m_new, lim)
        if len(poly2):
            fig.add_trace(go.Scatter(x=np.append(poly2[:, 0], poly2[0, 0]), y=np.append(poly2[:, 1], poly2[0, 1]),
                                     fill="toself", fillcolor=REGION_NEW, mode="lines", line=dict(color=SCEN, width=1.5, dash="dash"),
                                     name="zulässiger Bereich (Szenario)", hoverinfo="skip"))
        if new is not None:
            _iso_line(fig, m_new, new, lim, SCEN, "Zielfunktion (Szenario)")

    fig.add_trace(go.Scatter(
        x=[base.values[x]], y=[base.values[y]], mode="markers",
        marker=dict(size=13, color=BASE, line=dict(color="white", width=2)),
        name="Optimum (Baseline)",
        hovertemplate=f"{x} = %{{x:,.4g}}<br>{y} = %{{y:,.4g}}<br>z = {base.objective:,.4g}<extra>Baseline</extra>"))
    if new is not None:
        fig.add_trace(go.Scatter(
            x=[new.values[x]], y=[new.values[y]], mode="markers",
            marker=dict(size=13, color=SCEN, line=dict(color="white", width=2)),
            name="Optimum (Szenario)",
            hovertemplate=f"{x} = %{{x:,.4g}}<br>{y} = %{{y:,.4g}}<br>z = {new.objective:,.4g}<extra>Szenario</extra>"))

    _layout(fig, x, y)
    fig.update_xaxes(range=[min(0, m.var(x).low), lim])
    fig.update_yaxes(range=[min(0, m.var(y).low), lim])
    return fig


# --------------------------------------------------------------------------- Sensitivitätskurve
def curve_plot(df: pd.DataFrame, label: str, current: float, base_value: float,
               lo: float, hi: float, base_obj: float) -> go.Figure:
    """z*(Parameter): stückweise linear, Knicke an den Intervallgrenzen."""
    fig = go.Figure()
    for bound, name in ((lo, "untere Grenze"), (hi, "obere Grenze")):
        if math.isfinite(bound):
            fig.add_vline(x=bound, line=dict(color=MUTED, width=1, dash="dash"),
                          annotation_text=f"{name}: {bound:,.4g}", annotation_font_color=MUTED)
    fig.add_trace(go.Scatter(x=df["value"], y=df["objective"], mode="lines", line=dict(color=BASE, width=2),
                             name="optimaler Zielwert z*", connectgaps=False,
                             hovertemplate=f"{label} = %{{x:,.4g}}<br>z* = %{{y:,.4g}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[base_value], y=[base_obj], mode="markers",
                             marker=dict(size=11, color=BASE, line=dict(color="white", width=2)), name="Baseline"))
    row = df.iloc[(df["value"] - current).abs().argsort()[:1]]
    fig.add_trace(go.Scatter(x=[current], y=row["objective"], mode="markers",
                             marker=dict(size=13, color=SCEN, line=dict(color="white", width=2)), name="Szenario"))
    return _layout(fig, label, "optimaler Zielwert z*")


# --------------------------------------------------------------------------- Balken
def bars_plot(base: Solution, new: Solution | None) -> go.Figure:
    names = list(base.values)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[base.values[n] for n in names], name="Baseline", marker_color=BASE))
    if new is not None:
        fig.add_trace(go.Bar(x=names, y=[new.values[n] for n in names], name="Szenario", marker_color=SCEN))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    _layout(fig, "Entscheidungsvariable", "optimaler Wert")
    fig.update_layout(height=300)
    return fig
