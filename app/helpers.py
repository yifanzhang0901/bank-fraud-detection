"""Framework-independent helpers used by the Streamlit application."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src import FraudPredictor, InputValidationError
from src.config import RAW_INPUT_FEATURES


PREDICTION_COLUMNS = (
    "fraud_score",
    "predicted_class",
    "requires_review",
    "risk_level",
    "decision_threshold",
)


def build_csv_template(rows: int = 1) -> pd.DataFrame:
    """Return a valid raw-input template in the documented column order."""

    if rows < 1:
        raise ValueError("Template rows must be at least one.")
    template = pd.DataFrame(0.0, index=range(rows), columns=RAW_INPUT_FEATURES)
    return template


def score_uploaded_frame(
    predictor: FraudPredictor,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Score uploaded transactions while preserving non-conflicting metadata."""

    conflicts = [column for column in PREDICTION_COLUMNS if column in frame.columns]
    if conflicts:
        raise InputValidationError(
            f"Uploaded data contains reserved output columns: {conflicts}"
        )
    predictions = predictor.predict_frame(frame, allow_extra_columns=True)
    return pd.concat([frame.copy(), predictions], axis=1)


def summarize_predictions(scored: pd.DataFrame) -> dict[str, float | int]:
    """Calculate compact operational statistics for a scored batch."""

    if scored.empty:
        raise ValueError("Scored data must contain at least one transaction.")
    alerts = int(scored["requires_review"].sum())
    return {
        "transactions": len(scored),
        "alerts": alerts,
        "review_rate": alerts / len(scored),
        "maximum_score": float(scored["fraud_score"].max()),
    }


def build_review_queue(scored: pd.DataFrame) -> pd.DataFrame:
    """Return model-flagged transactions ordered by descending risk score."""

    required_columns = {"requires_review", "fraud_score"}
    missing_columns = required_columns.difference(scored.columns)
    if missing_columns:
        raise ValueError(
            "Scored data is missing review-queue columns: "
            f"{sorted(missing_columns)}"
        )
    return (
        scored.loc[scored["requires_review"].astype(bool)]
        .sort_values("fraud_score", ascending=False)
        .reset_index(drop=True)
    )


def positive_class_shap_values(raw_values, feature_count: int) -> np.ndarray:
    """Normalize SHAP outputs from supported binary-classifier API variants."""

    if isinstance(raw_values, Sequence) and not isinstance(raw_values, np.ndarray):
        if len(raw_values) != 2:
            raise ValueError("Expected SHAP outputs for two classes.")
        values = np.asarray(raw_values[1])
    else:
        values = np.asarray(raw_values)
        if values.ndim == 3:
            if values.shape[-1] != 2:
                raise ValueError("Expected the final SHAP dimension to contain two classes.")
            values = values[:, :, 1]

    if values.ndim != 2 or values.shape[1] != feature_count:
        raise ValueError(
            "Unexpected SHAP shape; "
            f"received {values.shape}, expected (rows, {feature_count})."
        )
    return values


def local_explanation(
    explainer,
    prepared_features: pd.DataFrame,
    *,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the strongest signed SHAP contributions for one transaction."""

    if len(prepared_features) != 1:
        raise ValueError("Local explanation requires exactly one transaction.")
    raw_values = explainer.shap_values(prepared_features, check_additivity=False)
    values = positive_class_shap_values(raw_values, prepared_features.shape[1])[0]
    explanation = pd.DataFrame(
        {
            "feature": prepared_features.columns,
            "feature_value": prepared_features.iloc[0].to_numpy(dtype=float),
            "shap_value": values,
        }
    )
    explanation["absolute_shap"] = explanation["shap_value"].abs()
    return explanation.nlargest(top_n, "absolute_shap").sort_values("shap_value")
