"""Tests for data-quality, drift, and delayed-performance monitoring."""

from copy import deepcopy

import pandas as pd
import pytest

from src import (
    build_reference_profile,
    inspect_data_quality,
    monitor_batch,
    population_stability_index,
)


def test_population_stability_index_is_zero_for_identical_distributions() -> None:
    """An unchanged distribution must have zero PSI."""

    proportions = [0.2, 0.3, 0.5]
    assert population_stability_index(proportions, proportions) == pytest.approx(0.0)


def test_population_stability_index_detects_large_shift() -> None:
    """A strongly redistributed population must produce a large PSI value."""

    psi = population_stability_index([0.8, 0.1, 0.1], [0.1, 0.1, 0.8])
    assert psi > 0.20


def test_data_quality_reports_missing_and_extra_fields(
    valid_transactions: pd.DataFrame,
) -> None:
    """Quality diagnostics must identify schema violations before scoring."""

    invalid = valid_transactions.drop(columns="V1").assign(transaction_id="sample")
    quality = inspect_data_quality(invalid)
    assert not quality["passed"]
    assert quality["missing_required_columns"] == ["V1"]
    assert quality["extra_columns"] == ["transaction_id"]


def test_unchanged_batch_passes_drift_monitoring(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """A batch identical to its reference must not create drift alerts."""

    profile = build_reference_profile(predictor, valid_transactions)
    assert profile["performance_baseline_source"] == "locked_validation_operating_point"
    assert profile["performance_baseline"]["Recall"] == pytest.approx(
        predictor.decision_lock["validation_operating_point"]["Recall"]
    )
    report = monitor_batch(predictor, profile, valid_transactions)
    assert report["overall_status"] == "PASS"
    assert report["score_drift"]["psi"] == pytest.approx(0.0)
    assert all(row["psi"] == pytest.approx(0.0) for row in report["feature_drift"])
    assert "Time_hours" not in {row["feature"] for row in report["feature_drift"]}
    assert report["time_coverage"]["span_hours"] == pytest.approx(2.0)
    assert report["alerts"] == []


def test_shifted_feature_creates_drift_alert(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """A material feature shift must be visible in the monitoring report."""

    profile = build_reference_profile(predictor, valid_transactions)
    shifted = valid_transactions.copy()
    shifted["V1"] = shifted["V1"] + 100.0
    report = monitor_batch(predictor, profile, shifted)
    v1_result = next(row for row in report["feature_drift"] if row["feature"] == "V1")
    assert v1_result["status"] == "ALERT"
    assert report["overall_status"] == "ALERT"
    assert any(alert["category"] == "feature_drift" for alert in report["alerts"])


def test_delayed_labels_enable_performance_metrics(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """PR-AUC, precision, and recall should appear only after labels arrive."""

    profile = build_reference_profile(predictor, valid_transactions)
    scored = predictor.predict_frame(valid_transactions)
    median_score = scored["fraud_score"].median()
    labeled = valid_transactions.assign(
        Class=(scored["fraud_score"] >= median_score).astype(int).to_numpy()
    )
    report = monitor_batch(predictor, profile, labeled)
    assert report["performance"]["status"] == "AVAILABLE"
    assert set(("PR_AUC", "Precision", "Recall")).issubset(report["performance"])


def test_reference_contract_mismatch_is_rejected(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Monitoring must not compare batches against another model's profile."""

    profile = build_reference_profile(predictor, valid_transactions)
    incompatible = deepcopy(profile)
    incompatible["model_name"] = "different model"
    with pytest.raises(ValueError, match="does not match"):
        monitor_batch(predictor, incompatible, valid_transactions)
