"""Smoke-Test der Oberfläche mit Streamlits eingebautem AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_startet_und_reagiert_auf_delta():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value == "535"
    at.slider(key="delta").set_value(700.0).run()
    assert at.metric[1].value == "570"
    assert at.success  # im Gültigkeitsintervall
    at.slider(key="delta").set_value(2000.0).run()
    assert at.metric[1].value == "600"
    assert at.warning  # Basiswechsel
