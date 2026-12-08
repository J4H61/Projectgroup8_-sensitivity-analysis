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
def _halfplanes(m: LPModel, view: tuple[float, float, float, float] | None = None):
    """Alle Restriktionen als a·x <= b (inkl. Variablenschranken und optional Zeichenfenster)."""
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
        if v.up is not None:
            hp.append((e, v.up))
    if view is not None:
        x0, x1, y0, y1 = view
        hp += [(np.array([-1.0, 0]), -x0), (np.array([1.0, 0]), x1),
               (np.array([0, -1.0]), -y0), (np.array([0, 1.0]), y1)]
    return hp


def feasible_polygon(m: LPModel, view: tuple[float, float, float, float]) -> np.ndarray:
    """Ecken des zulässigen Bereichs, geschnitten mit dem Fenster `view` = (x0, x1, y0, y1)."""
    hp = _halfplanes(m, view)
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


def _view(models: list[LPModel], sols: list[Solution]) -> tuple[tuple[float, float, float, float], bool]:
    """Zeichenfenster (x0, x1, y0, y1) und ob der zulässige Bereich darin vollständig liegt.

    Negative Untergrenzen werden berücksichtigt. Ist der Bereich unbeschränkt, orientiert sich das
    Fenster an Achsenabschnitten, Schranken und Optimum, und `bounded` ist False.
    """
    m0 = models[0]
    x, y = (v.name for v in m0.variables)
    scale = [abs(c.rhs / a) for m in models for c in m.constraints for a in c.coefs.values() if a]
    scale += [abs(v.low) for m in models for v in m.variables]
    scale += [abs(v.up) for m in models for v in m.variables if v.up is not None]
    big = 10 * max(scale + [1.0])
    xs, ys, bounded = [0.0], [0.0], True
    for m in models:
        poly = feasible_polygon(m, (-big, big, -big, big))
        if len(poly) and np.abs(poly).max() < 0.999 * big:
            xs += list(poly[:, 0]); ys += list(poly[:, 1])
        else:
            bounded = False
            xs += [m.var(x).low] + [c.rhs / c.coefs[x] for c in m.constraints if c.coefs.get(x)]
            ys += [m.var(y).low] + [c.rhs / c.coefs[y] for c in m.constraints if c.coefs.get(y)]
    xs += [s.values[x] for s in sols]
    ys += [s.values[y] for s in sols]
    xs = [v for v in xs if abs(v) < big]
    ys = [v for v in ys if abs(v) < big]
    px = 0.15 * max(max(xs) - min(xs), 1.0)
    py = 0.15 * max(max(ys) - min(ys), 1.0)
    return (min(xs) - px, max(xs) + px, min(ys) - py, max(ys) + py), bounded


def _segment(a: float, b: float, rhs: float, view) -> tuple[np.ndarray, np.ndarray] | None:
    """Sichtbares Stück der Geraden a·x + b·y = rhs im Fenster."""
    x0, x1, y0, y1 = view
    if abs(b) > 1e-12:
        px = np.linspace(x0, x1, 401)
        py = (rhs - a * px) / b
    elif abs(a) > 1e-12:
        py = np.linspace(y0, y1, 401)
        px = np.full_like(py, rhs / a)
    else:
        return None
    ok = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
    return (px[ok], py[ok]) if ok.sum() >= 2 else None


def _constraint_lines(fig, m: LPModel, view, color: str, show_names: bool):
    x, y = (v.name for v in m.variables)
    for c in m.constraints:
        a, b = c.coefs.get(x, 0.0), c.coefs.get(y, 0.0)
        seg = _segment(a, b, c.rhs, view)
        if seg is None:
            continue
        px, py = seg
        fig.add_trace(go.Scatter(
            x=[px[0], px[-1]], y=[py[0], py[-1]], mode="lines", line=dict(color=color, width=1.5),
            name=c.name, showlegend=False,
            hovertemplate=f"{c.name}: {a:g}·{x} + {b:g}·{y} {c.sense} {c.rhs:g}<extra></extra>"))
        if show_names:
            k = int(len(px) * 0.7)
            fig.add_annotation(x=px[k], y=py[k], text=c.name, showarrow=False,
                               font=dict(color=MUTED, size=12), bgcolor="rgba(255,255,255,0.8)")


def _iso_line(fig, m: LPModel, sol: Solution, view, color: str, name: str):
    x, y = (v.name for v in m.variables)
    seg = _segment(m.var(x).obj_coef, m.var(y).obj_coef, sol.objective, view)
    if seg is None:
        return
    px, py = seg
    fig.add_trace(go.Scatter(x=[px[0], px[-1]], y=[py[0], py[-1]], mode="lines",
                             line=dict(color=color, width=2, dash="dot"), name=name,
                             hovertemplate=f"{name}: z = {sol.objective:,.4g}<extra></extra>"))


def _polygon_trace(poly: np.ndarray, fill: str, line: dict, name: str) -> go.Scatter:
    return go.Scatter(x=np.append(poly[:, 0], poly[0, 0]), y=np.append(poly[:, 1], poly[0, 1]),
                      fill="toself", fillcolor=fill, mode="lines", line=line, name=name, hoverinfo="skip")


def feasible_region_plot(m: LPModel, base: Solution,
                         m_new: LPModel | None = None, new: Solution | None = None) -> go.Figure:
    """Zulässiger Bereich, Constraints, Isogewinnlinie, optimale Ecke (nur für 2 Variablen)."""
    if len(m.variables) != 2:
        raise ValueError("Lösungsraum-Graph gibt es nur für genau 2 Variablen.")
    x, y = (v.name for v in m.variables)
    models = [m] + ([m_new] if m_new is not None else [])
    view, bounded = _view(models, [base] + ([new] if new is not None else []))
    fig = go.Figure()

    poly = feasible_polygon(m, view)
    if len(poly):
        fig.add_trace(_polygon_trace(poly, REGION, dict(color=BASE, width=0), "zulässiger Bereich"))
    _constraint_lines(fig, m, view, MUTED, show_names=True)
    _iso_line(fig, m, base, view, BASE, "Zielfunktion (Baseline)")

    if m_new is not None:
        poly2 = feasible_polygon(m_new, view)
        if len(poly2):
            fig.add_trace(_polygon_trace(poly2, REGION_NEW, dict(color=SCEN, width=1.5, dash="dash"),
                                         "zulässiger Bereich (Szenario)"))
        if new is not None:
            _iso_line(fig, m_new, new, view, SCEN, "Zielfunktion (Szenario)")

    for sol, color, label in ((base, BASE, "Baseline"), (new, SCEN, "Szenario")):
        if sol is None:
            continue
        fig.add_trace(go.Scatter(
            x=[sol.values[x]], y=[sol.values[y]], mode="markers",
            marker=dict(size=13, color=color, line=dict(color="white", width=2)), name=f"Optimum ({label})",
            hovertemplate=f"{x} = %{{x:,.4g}}<br>{y} = %{{y:,.4g}}<br>z = {sol.objective:,.4g}<extra>{label}</extra>"))

    if not bounded:
        fig.add_annotation(xref="paper", yref="paper", x=1, y=0, xanchor="right", yanchor="bottom",
                           text="Zulässiger Bereich ist unbeschränkt und wird am Rand abgeschnitten dargestellt.",
                           showarrow=False, font=dict(color=MUTED, size=11), bgcolor="rgba(255,255,255,0.85)")

    _layout(fig, x, y)
    fig.update_xaxes(range=[view[0], view[1]])
    fig.update_yaxes(range=[view[2], view[3]])
    return fig


# --------------------------------------------------------------------------- Sensitivitätskurve
def curve_plot(df: pd.DataFrame, label: str, current: float, base_value: float,
               lo: float | None, hi: float | None, base_obj: float, scen_obj: float | None) -> go.Figure:
    """z*(Parameter): stückweise linear, Knicke an den Intervallgrenzen.

    `scen_obj` ist der exakt neu berechnete Zielwert des Szenarios (nicht aus der Stichprobe interpoliert).
    None = Szenario nicht lösbar.
    """
    fig = go.Figure()
    for bound, name in ((lo, "untere Grenze"), (hi, "obere Grenze")):
        if bound is not None and math.isfinite(bound):
            fig.add_vline(x=bound, line=dict(color=MUTED, width=1, dash="dash"),
                          annotation_text=f"{name}: {bound:,.4g}", annotation_font_color=MUTED)
    fig.add_trace(go.Scatter(x=df["value"], y=df["objective"], mode="lines", line=dict(color=BASE, width=2),
                             name="optimaler Zielwert z*", connectgaps=False,
                             hovertemplate=f"{label} = %{{x:,.4g}}<br>z* = %{{y:,.4g}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[base_value], y=[base_obj], mode="markers",
                             marker=dict(size=11, color=BASE, line=dict(color="white", width=2)), name="Baseline"))
    if scen_obj is not None:
        fig.add_trace(go.Scatter(x=[current], y=[scen_obj], mode="markers",
                                 marker=dict(size=13, color=SCEN, line=dict(color="white", width=2)), name="Szenario",
                                 hovertemplate=f"{label} = %{{x:,.4g}}<br>z* = %{{y:,.4g}}<extra>Szenario</extra>"))
    else:
        fig.add_vline(x=current, line=dict(color=SCEN, width=2), annotation_text="Szenario: nicht lösbar",
                      annotation_font_color=SCEN)
    return _layout(fig, label, "optimaler Zielwert z*")


def objective_change_plot(base_obj: float, scen_obj: float | None, predicted: float) -> go.Figure:
    """Zielwert Baseline, Prognose und tatsächlich neu gelöst als Balken nebeneinander."""
    names = ["Baseline", "Prognose", "neu gelöst"]
    vals = [base_obj, base_obj + predicted, scen_obj]
    colors = [BASE, MUTED, SCEN]
    fig = go.Figure(go.Bar(x=names, y=[v if v is not None else 0 for v in vals], marker_color=colors,
                           text=["nicht lösbar" if v is None else f"{v:,.4g}" for v in vals], textposition="outside",
                           hovertemplate="%{x}: %{y:,.4g}<extra></extra>", showlegend=False))
    _layout(fig, "", "Zielfunktionswert z*")
    fig.update_layout(height=300)
    return fig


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
