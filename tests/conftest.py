# -*- coding: utf-8 -*-
"""pytest fixtures: the bundled synthetic sample is the default dataset."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from claims_pipeline import config as C, data_io  # noqa: E402

C.use_sample()


@pytest.fixture(scope="session")
def data():
    tr, te = data_io.load_fe()
    q1 = data_io.load_q1()
    return tr, te, q1


@pytest.fixture(scope="session")
def labels(data):
    return data_io.labels_from_q1(data[2])
