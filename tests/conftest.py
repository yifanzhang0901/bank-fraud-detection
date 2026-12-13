"""Shared fixtures for inference-module tests."""

import numpy as np
import pandas as pd
import pytest

from src import load_default_predictor


@pytest.fixture(scope="session")
def predictor():
    """Load and verify the locked model once for the test session."""

    return load_default_predictor()


@pytest.fixture()
def valid_transactions() -> pd.DataFrame:
    """Create deterministic raw transactions without using target labels."""

    rows = 3
    data = {
        "Time": [0.0, 3600.0, 7200.0],
        **{
            f"V{index}": np.linspace(-0.2, 0.2, rows) * index / 28
            for index in range(1, 29)
        },
        "Amount": [0.0, 25.5, 100.0],
    }
    return pd.DataFrame(data, index=[101, 205, 999])
