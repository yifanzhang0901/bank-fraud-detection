"""Smoke tests for the Streamlit application."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_streamlit_app_loads_without_exceptions() -> None:
    """The complete application must render all three workflows successfully."""

    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not app.exception
    assert len(app.tabs) == 3
    assert len(app.number_input) == 30


def test_single_transaction_workflow_runs() -> None:
    """Submitting the default transaction must produce a valid score card."""

    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    app.button[0].click().run(timeout=60)
    assert not app.exception
    displayed_metrics = {metric.label: metric.value for metric in app.metric}
    assert "Fraud risk score" in displayed_metrics
    assert "Locked threshold" in displayed_metrics
    assert "Review decision" in displayed_metrics
