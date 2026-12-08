import math

import numpy as np
import pytest

import sensitivity as sa
import visualization as viz
from optimizer import solve

# Schokoladenbeispiel P1: Arbeitsstunden -> (weiß, dunkel, Gewinn)
SCHOKOLADE = [
    (2000, 4000, 0, 400),
    (2500, 5000, 0, 500),
    (3200, 5000, 700, 535),
    (3900, 5000, 1400, 570),
    (4500, 5000, 2000, 600),
    (5500, 5000, 2000, 600),
]


@pytest.mark.parametrize("hours, white, dark, profit", SCHOKOLADE)
def test_schokolade_tabelle(load, hours, white, dark, profit):
    m = load("schokolade")
    s = solve(sa.apply_delta(m, "labour", "rhs", hours - m.con("labour").rhs))
    assert s.objective == pytest.approx(profit)
    assert s.values == pytest.approx({"white": white, "dark": dark})


def test_schokolade_intervall_und_schattenpreis(load):
    m = load("schokolade")
    base, rng = solve(m), sa.ranges(m)
    assert base.shadow_prices["labour"] == pytest.approx(0.05)
    assert (rng.rhs_lo["labour"], rng.rhs_hi["labour"]) == pytest.approx((2500, 4500))
    # nicht bindend: Intervall [Aktivität, ∞)
    assert rng.rhs_lo["demand_dark"] == pytest.approx(700) and math.isinf(rng.rhs_hi["demand_dark"])


def test_uebung8_1_intervalle(load):
    rng = sa.ranges(load("uebung8_1"))
    assert rng.rhs_lo == pytest.approx({"C1": 44.6667, "C2": 36}, rel=1e-4)
    assert rng.rhs_hi == pytest.approx({"C1": 670, "C2": 540})
    assert rng.cost_lo == pytest.approx({"l": 666.6667, "p": 600}, rel=1e-4)
    assert rng.cost_hi == pytest.approx({"l": 10000, "p": 9000})


def test_prognose_gleich_ist_im_intervall(load):
    m = load("schokolade")
    base, rng = solve(m), sa.ranges(m)
    sc = sa.scenario(m, base, rng, "labour", "rhs", 700)
    assert sc.in_range and sc.dz_actual == pytest.approx(sc.dz_predicted) == pytest.approx(35)


def test_prognose_falsch_ausserhalb(load):
    m = load("schokolade")
    base, rng = solve(m), sa.ranges(m)
    sc = sa.scenario(m, base, rng, "labour", "rhs", 2000)
    assert not sc.in_range
    assert sc.dz_actual == pytest.approx(65) and sc.dz_predicted == pytest.approx(100)


def test_zielkoeffizient_im_intervall_loesung_bleibt(load):
    m = load("uebung8_1")
    base, rng = solve(m), sa.ranges(m)
    sc = sa.scenario(m, base, rng, "l", "obj", 1000)
    assert sc.in_range
    assert sc.new.values == pytest.approx(base.values)
    assert sc.dz_actual == pytest.approx(29 * 1000)


@pytest.mark.parametrize("name", ["uebung8_1", "hausaufgabe8_p3", "schokolade", "diaet_min"])
def test_intervalle_numerisch_bestaetigt(load, name):
    """Knapp innerhalb der Intervallgrenzen muss der Schattenpreis bzw. x* gleich bleiben."""
    m = load(name)
    base, rng = solve(m), sa.ranges(m)
    for c in m.constraints:
        for b in (rng.rhs_lo[c.name], rng.rhs_hi[c.name]):
            if not math.isfinite(b):
                continue
            inside = b + (1e-3 * (1 + abs(b))) * (1 if b == rng.rhs_lo[c.name] else -1)
            s = solve(sa.apply_delta(m, c.name, "rhs", inside - c.rhs))
            assert s.shadow_prices[c.name] == pytest.approx(base.shadow_prices[c.name], abs=1e-6)
    for v in m.variables:
        for cv in (rng.cost_lo[v.name], rng.cost_hi[v.name]):
            if not math.isfinite(cv):
                continue
            inside = cv + (1e-3 * (1 + abs(cv))) * (1 if cv == rng.cost_lo[v.name] else -1)
            s = solve(sa.apply_delta(m, v.name, "obj", inside - v.obj_coef))
            assert s.values == pytest.approx(base.values, abs=1e-5)


def test_szenario_unzulaessig_wird_abgefangen(load):
    m = load("diaet_min")
    base, rng = solve(m), sa.ranges(m)
    sc = sa.scenario(m, base, rng, "fett_max", "rhs", -60)
    assert sc.new is None and "unzulässig" in sc.error


def test_kurve_hat_knicke_an_intervallgrenzen(load):
    m = load("schokolade")
    df = sa.curve(m, "labour", "rhs", np.array([-1200, -700, 0, 700, 1300, 2300]))
    assert list(df["objective"]) == pytest.approx([400, 500, 535, 570, 600, 600])


def test_plots_laufen(load):
    m = load("schokolade")
    base, rng = solve(m), sa.ranges(m)
    m2 = sa.apply_delta(m, "labour", "rhs", 700)
    assert viz.feasible_region_plot(m, base, m2, solve(m2)).data
    df = sa.curve(m, "labour", "rhs", np.linspace(-1000, 1000, 21))
    fig = viz.curve_plot(df, "labour", 3950, 3200, 2500, 4500, base.objective, 572.5)
    # Szenariopunkt ist der exakt berechnete Wert, nicht der nächste Stichprobenpunkt
    assert fig.data[-1].y[0] == pytest.approx(572.5)
    assert viz.curve_plot(df, "labour", 3950, 3200, None, None, base.objective, None).data
    assert viz.bars_plot(base, None).data
    assert viz.objective_change_plot(535, 570, 35).data


def test_degeneration_wird_erkannt():
    """Bei Degeneration sind Schattenpreise einseitig: Die App darf sich weder auf das Intervall
    noch auf 'außerhalb = falsch' verlassen, sondern muss Prognose und Neu-Lösen vergleichen."""
    from lp_model import Constraint, LPModel, Variable
    m = LPModel("deg", "max", [Variable("x", 1.0)],
                [Constraint("A", {"x": 1}, "<=", 2), Constraint("B", {"x": 2}, "<=", 4)])
    base, rng = solve(m), sa.ranges(m)
    assert sa.is_degenerate(m, base)
    results = [sa.scenario(m, base, rng, n, "rhs", d) for n in ("A", "B") for d in (-0.5, 0.5, 3.0)]
    # es gibt Fälle, in denen Intervall und tatsächliches Ergebnis nicht zusammenpassen
    assert any(r.in_range != r.prediction_matches for r in results)


def test_nicht_degeneriert(load):
    m = load("schokolade")
    assert not sa.is_degenerate(m, solve(m))


def test_szenario_ohne_intervalle():
    from lp_model import LPModel
    import json, pathlib
    m = LPModel.load(pathlib.Path(__file__).parents[1] / "datasets" / "schokolade.json")
    base = solve(m)
    sc = sa.scenario(m, base, None, "labour", "rhs", 700)
    assert sc.in_range is None and sc.dz_actual == pytest.approx(35)
    assert sa.default_delta_range(m, None, "labour", "rhs")


def test_loesungsraum_negative_untergrenzen():
    from lp_model import Constraint, LPModel, Variable
    m = LPModel("neg", "max", [Variable("x", 1.0, low=-5), Variable("y", 1.0, low=-3)],
                [Constraint("C", {"x": 1, "y": 1}, "<=", 2)])
    base = solve(m)
    view, bounded = viz._view([m], [base])
    assert view[0] <= -5 and view[2] <= -3 and not bounded is False
    poly = viz.feasible_polygon(m, view)
    assert poly[:, 0].min() == pytest.approx(-5) and poly[:, 1].min() == pytest.approx(-3)
    assert viz.feasible_region_plot(m, base).data


def test_loesungsraum_unbeschraenkt_wird_markiert():
    from lp_model import Constraint, LPModel, Variable
    m = LPModel("unb", "min", [Variable("x", 1.0), Variable("y", 1.0)],
                [Constraint("C", {"x": 1, "y": 2}, ">=", 4)])
    base = solve(m)
    _, bounded = viz._view([m], [base])
    assert bounded is False
    fig = viz.feasible_region_plot(m, base)
    assert any("unbeschränkt" in (a.text or "") for a in fig.layout.annotations)
