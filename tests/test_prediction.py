"""Tests for single and batch fraud predictions."""

import numpy as np
import pandas as pd
import pytest

from src import InputValidationError


EXPECTED_OUTPUT_COLUMNS = [
    "fraud_score",
    "predicted_class",
    "requires_review",
    "risk_level",
    "decision_threshold",
]


def test_batch_prediction_schema_and_locked_decision(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Batch output must expose scores and decisions under the locked policy."""

    result = predictor.predict_frame(valid_transactions)

    assert result.columns.tolist() == EXPECTED_OUTPUT_COLUMNS
    assert result.index.tolist() == valid_transactions.index.tolist()
    assert result["fraud_score"].between(0, 1).all()
    assert result["decision_threshold"].eq(predictor.threshold).all()
    expected_class = (result["fraud_score"] >= predictor.threshold).astype(np.int8)
    pd.testing.assert_series_equal(
        result["predicted_class"], expected_class, check_names=False
    )
    assert result["requires_review"].eq(result["predicted_class"].astype(bool)).all()
    assert set(result["risk_level"]).issubset({"Low", "Medium", "High"})


def test_wrapper_scores_equal_direct_model_scores(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """The serving wrapper must not alter the fitted model's scores."""

    prepared = predictor.prepare_features(valid_transactions)
    expected = predictor.model.predict_proba(prepared)[:, 1]
    actual = predictor.predict_frame(valid_transactions)["fraud_score"].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


def test_single_mapping_matches_one_row_batch(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Single-record and batch interfaces must return the same decision."""

    transaction = valid_transactions.iloc[1].to_dict()
    single = predictor.predict_one(transaction)
    batch = predictor.predict_frame(valid_transactions.iloc[[1]]).iloc[0]

    assert single["fraud_score"] == pytest.approx(batch["fraud_score"], abs=1e-15)
    assert single["predicted_class"] == int(batch["predicted_class"])
    assert single["requires_review"] == bool(batch["requires_review"])
    assert single["risk_level"] == batch["risk_level"]
    assert single["decision_threshold"] == predictor.threshold


def test_reordered_input_produces_identical_predictions(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Prediction results must remain stable when raw columns are reordered."""

    expected = predictor.predict_frame(valid_transactions)
    reversed_input = valid_transactions.loc[:, valid_transactions.columns[::-1]]
    actual = predictor.predict_frame(reversed_input)
    pd.testing.assert_frame_equal(actual, expected)


def test_target_column_is_blocked_unless_explicitly_allowed(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Reject target leakage by default while supporting controlled CSV workflows."""

    with_target = valid_transactions.assign(Class=[0, 1, 0])
    with pytest.raises(InputValidationError, match="Unexpected columns"):
        predictor.predict_frame(with_target)

    expected = predictor.predict_frame(valid_transactions)
    actual = predictor.predict_frame(with_target, allow_extra_columns=True)
    pd.testing.assert_frame_equal(actual, expected)
