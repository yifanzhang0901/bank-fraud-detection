"""Input validation and deterministic feature preparation."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .config import RAW_INPUT_FEATURES


class InputValidationError(ValueError):
    """Raised when transaction input violates the inference contract."""


def _to_dataframe(data: pd.DataFrame | pd.Series | Mapping) -> pd.DataFrame:
    """Convert supported transaction inputs to a defensive DataFrame copy."""

    if isinstance(data, pd.DataFrame):
        frame = data.copy(deep=True)
    elif isinstance(data, pd.Series):
        frame = data.to_frame().T
    elif isinstance(data, Mapping):
        frame = pd.DataFrame([dict(data)])
    else:
        raise InputValidationError(
            "Input must be a pandas DataFrame, pandas Series, or mapping."
        )

    if frame.empty:
        raise InputValidationError("Input must contain at least one transaction.")
    if frame.columns.has_duplicates:
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise InputValidationError(f"Duplicate input columns are not allowed: {duplicates}")
    return frame


def validate_raw_transactions(
    data: pd.DataFrame | pd.Series | Mapping,
    *,
    allow_extra_columns: bool = False,
) -> pd.DataFrame:
    """Validate raw transaction fields and return them in contract order.

    Required fields are ``Time``, ``V1`` through ``V28``, and ``Amount``.
    ``Time`` is elapsed seconds from the dataset origin and ``Amount`` is a
    non-negative transaction amount.
    """

    frame = _to_dataframe(data)
    required = list(RAW_INPUT_FEATURES)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise InputValidationError(f"Missing required columns: {missing}")

    extra = [column for column in frame.columns if column not in required]
    if extra and not allow_extra_columns:
        raise InputValidationError(f"Unexpected columns are not allowed: {extra}")

    invalid_types = [
        column
        for column in required
        if is_bool_dtype(frame[column].dtype) or not is_numeric_dtype(frame[column].dtype)
    ]
    if invalid_types:
        raise InputValidationError(
            f"All required columns must be numeric; invalid columns: {invalid_types}"
        )

    ordered = frame.loc[:, required].copy()
    values = ordered.to_numpy(dtype=float, copy=False)
    if not np.isfinite(values).all():
        invalid_locations = np.argwhere(~np.isfinite(values))
        examples = [
            {"row": ordered.index[row], "column": required[column]}
            for row, column in invalid_locations[:5]
        ]
        raise InputValidationError(
            f"NaN and infinite values are not allowed; examples: {examples}"
        )

    if (ordered["Time"] < 0).any():
        raise InputValidationError("Time must be non-negative.")
    if (ordered["Amount"] < 0).any():
        raise InputValidationError("Amount must be non-negative.")

    return ordered


def prepare_model_features(
    data: pd.DataFrame | pd.Series | Mapping,
    feature_order: list[str] | tuple[str, ...],
    *,
    allow_extra_columns: bool = False,
) -> pd.DataFrame:
    """Validate raw transactions and build model features deterministically."""

    raw = validate_raw_transactions(data, allow_extra_columns=allow_extra_columns)
    prepared = raw.drop(columns="Time").copy()
    prepared["Time_hours"] = raw["Time"] / 3600.0
    prepared["is_zero_amount"] = (raw["Amount"] == 0).astype(np.int8)

    missing_model_features = [
        feature for feature in feature_order if feature not in prepared.columns
    ]
    unexpected_model_features = [
        feature for feature in prepared.columns if feature not in feature_order
    ]
    if missing_model_features or unexpected_model_features:
        raise InputValidationError(
            "Prepared features do not match the model contract; "
            f"missing={missing_model_features}, unexpected={unexpected_model_features}"
        )

    return prepared.loc[:, list(feature_order)]
