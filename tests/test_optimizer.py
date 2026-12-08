import pytest

from lp_model import Constraint, InputError, LPModel, SolveError, Variable
from optimizer import solve
from validation import validate


def test_uebung8_1(load):
    s = solve(load("uebung8_1"))
    assert s.objective == pytest.approx(157000)
    assert s.values == pytest.approx({"l": 29, "p": 35})
    assert s.shadow_prices == pytest.approx({"C1": 500, "C2": 500})
    assert all(s.binding().values())


def test_hausaufgabe8_p3(load):
    s = solve(load("hausaufgabe8_p3"))
    assert s.objective == pytest.approx(360000)
    assert s.values == pytest.approx({"b": 30, "c": 140})
    assert s.shadow_prices == pytest.approx({"C1": 1000, "C2": 200, "C3": 0, "C4": 0})
    assert s.slack == pytest.approx({"C1": 0, "C2": 0, "C3": 20, "C4": 20})


def test_minimierung_mit_drei_variablen(load):
    s = solve(load("diaet_min"))
    assert s.status == "Optimal"
    assert s.objective == pytest.approx(6.7576, rel=1e-4)


def _lp(sense="max", cons=None, variables=None):
    return LPModel("t", sense,
                   [Variable("x", 1.0)] if variables is None else variables,
                   [Constraint("C", {"x": 1}, "<=", 5)] if cons is None else cons)


def test_infeasible():
    with pytest.raises(SolveError) as e:
        solve(_lp(cons=[Constraint("C1", {"x": 1}, "<=", -1)]))
    assert e.value.status == "Infeasible"


def test_unbounded():
    with pytest.raises(SolveError) as e:
        solve(_lp(cons=[Constraint("C1", {"x": 1}, ">=", 1)]))
    assert e.value.status == "Unbounded"


@pytest.mark.parametrize("model", [
    _lp(variables=[]),
    _lp(cons=[]),
    _lp(sense="maximize"),
    _lp(variables=[Variable("x 1", 1.0)]),
    _lp(variables=[Variable("x", 1.0), Variable("x", 2.0)]),
    _lp(variables=[Variable("x", "abc")]),
    _lp(variables=[Variable("x", float("nan"))]),
    _lp(variables=[Variable("x", 1.0, low=5, up=1)]),
    _lp(cons=[Constraint("C", {"x": 1}, "<", 5)]),
    _lp(cons=[Constraint("C", {"y": 1}, "<=", 5)]),
    _lp(cons=[Constraint("C", {"x": 0}, ">=", 5)]),
    _lp(cons=[Constraint("C", {"x": 1}, "<=", 5), Constraint("C", {"x": 1}, "<=", 6)]),
])
def test_ungueltige_eingaben(model):
    with pytest.raises(InputError):
        validate(model)


def test_warnung_bei_wirkungslosem_constraint():
    w = validate(_lp(cons=[Constraint("C", {"x": 1}, "<=", 5), Constraint("D", {"x": 0}, "<=", 5)]))
    assert any("wirkungslos" in x for x in w)
