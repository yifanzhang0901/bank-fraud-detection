"""Tests for framework-independent application helpers."""

import numpy as np
import pandas as pd
import pytest

from app.helpers import (
    build_review_queue,
    build_csv_template,
    positive_class_shap_values,
    score_uploaded_frame,
    summarize_predictions,
)
from src import InputValidationError
from src.config import RAW_INPUT_FEATURES


def test_csv_template_matches_raw_input_contract() -> None:
    """The downloadable template must contain every required raw field once."""

    template = build_csv_template(rows=2)
    assert template.columns.tolist() == list(RAW_INPUT_FEATURES)
    assert template.shape == (2, 30)
    assert template.eq(0.0).all().all()


def test_batch_scoring_preserves_metadata(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Uploaded identifiers must survive scoring without entering the model."""

    uploaded = valid_transactions.assign(transaction_id=["a", "b", "c"])
    scored = score_uploaded_frame(predictor, uploaded)
    assert scored["transaction_id"].tolist() == ["a", "b", "c"]
    assert scored["fraud_score"].between(0, 1).all()
    assert len(scored) == len(uploaded)


def test_reserved_prediction_columns_are_rejected(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Uploaded data must not overwrite application prediction fields."""

    conflicting = valid_transactions.assign(fraud_score=0.5)
    with pytest.raises(InputValidationError, match="reserved output columns"):
        score_uploaded_frame(predictor, conflicting)


def test_prediction_summary_matches_scored_rows(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Dashboard metrics must be derived from the scored output."""

    scored = score_uploaded_frame(predictor, valid_transactions)
    summary = summarize_predictions(scored)
    assert summary["transactions"] == 3
    assert summary["alerts"] == int(scored["requires_review"].sum())
    assert summary["review_rate"] == pytest.approx(summary["alerts"] / 3)
    assert summary["maximum_score"] == pytest.approx(scored["fraud_score"].max())


def test_review_queue_contains_only_flagged_rows_in_risk_order() -> None:
    """The operational download must contain only model-flagged transactions."""

    scored = pd.DataFrame(
        {
            "transaction_id": ["low", "highest", "high"],
            "fraud_score": [0.1, 0.9, 0.7],
            "requires_review": [False, True, True],
        }
    )
    review_queue = build_review_queue(scored)
    assert review_queue["transaction_id"].tolist() == ["highest", "high"]
    assert review_queue["requires_review"].all()


def test_shap_output_normalization_supports_binary_formats() -> None:
    """Normalize both list and three-dimensional binary SHAP outputs."""

    positive = np.array([[0.1, 0.2, 0.3]])
    list_format = [np.zeros_like(positive), positive]
    three_dimensional = np.stack([np.zeros_like(positive), positive], axis=-1)
    np.testing.assert_array_equal(positive_class_shap_values(list_format, 3), positive)
    np.testing.assert_array_equal(
        positive_class_shap_values(three_dimensional, 3), positive
    )
