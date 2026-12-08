import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest
from lp_model import LPModel


@pytest.fixture
def load():
    return lambda name: LPModel.load(ROOT / "datasets" / f"{name}.json")
