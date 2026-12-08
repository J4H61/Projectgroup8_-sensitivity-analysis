"""Smoke-Test der Oberfläche mit Streamlits eingebautem AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_startet_und_reagiert_auf_delta():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value == "535"
    at.slider(key="delta_slider").set_value(700.0).run()
    assert at.metric[1].value == "570"
    assert at.success  # im Gültigkeitsintervall
    at.slider(key="delta_slider").set_value(2000.0).run()
    assert at.metric[1].value == "600"
    assert at.warning  # Basiswechsel


def test_exaktes_delta_per_zahlenfeld():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.number_input(key="delta_input").set_value(700.0).run()
    assert not at.exception
    assert at.metric[1].value == "570"
    assert at.slider(key="delta_slider").value == 700.0


def test_ranging_fehler_bricht_app_nicht(monkeypatch):
    import sensitivity

    def kaputt(_):
        raise RuntimeError("Test")
    monkeypatch.setattr(sensitivity, "ranges", kaputt)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Gültigkeitsintervalle" in w.value for w in at.warning)
    at.slider(key="delta_slider").set_value(700.0).run()
    assert not at.exception and at.metric[1].value == "570"


def _app_module():
    """Nur die Hilfsfunktion aus app.py laden, ohne die Oberfläche auszuführen."""
    import ast
    import pandas as pd
    src = Path(APP).read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_names", "sync_constraint_columns")]
    ns = {"pd": pd}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), APP, "exec"), ns)
    return ns["sync_constraint_columns"]


def _frames():
    import pandas as pd
    vars_ = pd.DataFrame({"Name": ["white", "dark"], "Zielkoeffizient": [0.1, 0.05],
                          "Untergrenze": [0.0, 0.0], "Obergrenze": [None, None]})
    cons = pd.DataFrame({"Name": ["labour"], "white": [0.5], "dark": [1.0], "Relation": ["<="], "RHS": [3200.0]})
    return vars_, cons


def test_editor_variable_hinzufuegen_behaelt_eingaben():
    import pandas as pd
    sync = _app_module()
    old, cons = _frames()
    cons.loc[0, "RHS"] = 9999.0                      # ungespeicherte Bearbeitung in der Constraint-Tabelle
    new = pd.concat([old, pd.DataFrame([{"Name": "milk", "Zielkoeffizient": 0.2}])], ignore_index=True)
    out = sync(old, new, cons)
    assert list(out.columns) == ["Name", "white", "dark", "milk", "Relation", "RHS"]
    assert out.loc[0, "milk"] == 0 and out.loc[0, "RHS"] == 9999.0 and out.loc[0, "white"] == 0.5
    # nach dem Rerun ist alles synchron: keine Schleife
    assert sync(new, new, out) is None


def test_editor_umbenennen_und_loeschen():
    sync = _app_module()
    old, cons = _frames()
    renamed = old.copy(); renamed.loc[1, "Name"] = "dunkel"
    out = sync(old, renamed, cons)
    assert out.loc[0, "dunkel"] == 1.0
    deleted = old.iloc[[0]].reset_index(drop=True)
    out = sync(old, deleted, cons)
    assert list(out.columns) == ["Name", "white", "Relation", "RHS"]


def test_editor_leere_neue_zeile_und_doppelte_namen():
    import pandas as pd
    sync = _app_module()
    old, cons = _frames()
    empty = pd.concat([old, pd.DataFrame([{"Name": None}])], ignore_index=True)
    assert sync(old, empty, cons) is None
    dup = old.copy(); dup.loc[1, "Name"] = "white"
    assert sync(old, dup, cons) is None
