import os
from pathlib import Path

import pytest

os.environ.setdefault("NEOLINK_OFFLINE", "1")  # no test may use the network


@pytest.fixture(scope="session")
def data():
    return Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def links():
    return Path(__file__).parents[1] / "examples" / "links"
