"""Tests for raw transaction validation and feature preparation."""

import numpy as np
import pandas as pd
import pytest

from src import InputValidationError, prepare_model_features, validate_raw_transactions


def test_feature_preparation_matches_model_contract(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Derived features must be deterministic and contract ordered."""

    original = valid_transactions.copy(deep=True)
    prepared = prepare_model_features(valid_transactions, predictor.feature_order)

    assert prepared.columns.tolist() == list(predictor.feature_order)
    assert prepared.index.tolist() == valid_transactions.index.tolist()
    assert prepared["Time_hours"].tolist() == [0.0, 1.0, 2.0]
    assert prepared["is_zero_amount"].tolist() == [1, 0, 0]
    pd.testing.assert_frame_equal(valid_transactions, original)


def test_raw_column_order_does_not_change_prepared_features(
    predictor, valid_transactions: pd.DataFrame
) -> None:
    """Named fields, not caller column order, define feature semantics."""

    expected = prepare_model_features(valid_transactions, predictor.feature_order)
    reversed_input = valid_transactions.loc[:, valid_transactions.columns[::-1]]
    actual = prepare_model_features(reversed_input, predictor.feature_order)
    pd.testing.assert_frame_equal(actual, expected)


def test_explicitly_allowed_extra_columns_are_ignored(
    valid_transactions: pd.DataFrame,
) -> None:
    """Metadata may be retained only when the caller explicitly allows it."""

    with_metadata = valid_transactions.assign(transaction_id=["a", "b", "c"])
    validated = validate_raw_transactions(with_metadata, allow_extra_columns=True)
    assert "transaction_id" not in validated.columns


@pytest.mark.parametrize(
    ("label", "mutator", "message"),
    [
        ("missing field", lambda frame: frame.drop(columns="V1"), "Missing required"),
        ("extra field", lambda frame: frame.assign(Class=0), "Unexpected columns"),
        ("text amount", lambda frame: frame.assign(Amount="invalid"), "must be numeric"),
        ("boolean feature", lambda frame: frame.assign(V2=True), "must be numeric"),
        ("missing value", lambda frame: frame.assign(V3=np.nan), "NaN and infinite"),
        ("infinite value", lambda frame: frame.assign(V4=np.inf), "NaN and infinite"),
        ("negative time", lambda frame: frame.assign(Time=-1.0), "Time must be"),
        ("negative amount", lambda frame: frame.assign(Amount=-1.0), "Amount must be"),
    ],
)
def test_invalid_transactions_are_rejected(
    valid_transactions: pd.DataFrame, label, mutator, message
) -> None:
    """Invalid production inputs must fail instead of being silently coerced."""

    invalid = mutator(valid_transactions.copy())
    with pytest.raises(InputValidationError, match=message):
        validate_raw_transactions(invalid)


def test_duplicate_columns_are_rejected(valid_transactions: pd.DataFrame) -> None:
    """Duplicate names are ambiguous and must not reach the model."""

    duplicate = pd.concat(
        [valid_transactions, valid_transactions.loc[:, ["Time"]]], axis=1
    )
    with pytest.raises(InputValidationError, match="Duplicate input columns"):
        validate_raw_transactions(duplicate)


def test_empty_and_unsupported_inputs_are_rejected() -> None:
    """The public validator must reject inputs that contain no transactions."""

    with pytest.raises(InputValidationError, match="at least one transaction"):
        validate_raw_transactions(pd.DataFrame())
    with pytest.raises(InputValidationError, match="DataFrame"):
        validate_raw_transactions([[1, 2, 3]])
