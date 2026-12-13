"""Monitoring utilities for data quality, drift, and delayed model performance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from .config import RAW_INPUT_FEATURES
from .predict import FraudPredictor
from .validation import InputValidationError


MONITORING_SCHEMA_VERSION = "1.0"
MONITORING_NUMERIC_PRECISION = 12


@dataclass(frozen=True)
class MonitoringThresholds:
    """Operational alert thresholds used by the monitoring report."""

    psi_warning: float = 0.10
    psi_alert: float = 0.20
    relative_review_rate_warning: float = 0.50
    absolute_review_rate_warning: float = 0.001
    relative_pr_auc_drop_alert: float = 0.15
    relative_precision_drop_alert: float = 0.10
    relative_recall_drop_alert: float = 0.10


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def _to_native(value: Any) -> Any:
    """Convert NumPy scalar values to JSON-compatible Python values."""

    if isinstance(value, np.generic):
        return value.item()
    return value


def _quantile_cut_points(values: np.ndarray, bins: int) -> list[float]:
    """Create stable internal cut points from a numeric reference distribution."""

    finite = np.round(
        np.asarray(values, dtype=float), decimals=MONITORING_NUMERIC_PRECISION
    )
    if finite.size == 0 or not np.isfinite(finite).all():
        raise ValueError("Reference values must be non-empty and finite.")

    unique_values = np.unique(finite)
    if unique_values.size == 1:
        constant = float(unique_values[0])
        return [
            float(np.nextafter(constant, -np.inf)),
            float(np.nextafter(constant, np.inf)),
        ]
    if unique_values.size == 2:
        return [float((unique_values[0] + unique_values[1]) / 2.0)]

    quantiles = np.linspace(0, 1, bins + 1)[1:-1]
    return np.unique(np.quantile(finite, quantiles)).astype(float).tolist()


def _distribution(values: np.ndarray, cut_points: list[float]) -> list[float]:
    """Calculate proportions in bins defined by internal cut points."""

    numeric = np.round(
        np.asarray(values, dtype=float), decimals=MONITORING_NUMERIC_PRECISION
    )
    if numeric.size == 0 or not np.isfinite(numeric).all():
        raise ValueError("Monitoring values must be non-empty and finite.")
    stable_cut_points = np.round(
        np.asarray(cut_points, dtype=float), decimals=MONITORING_NUMERIC_PRECISION
    )
    indices = np.searchsorted(stable_cut_points, numeric, side="right")
    counts = np.bincount(indices, minlength=len(cut_points) + 1).astype(float)
    return (counts / counts.sum()).tolist()


def population_stability_index(
    reference_proportions: list[float],
    current_proportions: list[float],
    *,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI for two distributions defined on identical bins."""

    reference = np.asarray(reference_proportions, dtype=float)
    current = np.asarray(current_proportions, dtype=float)
    if reference.shape != current.shape or reference.ndim != 1:
        raise ValueError("PSI distributions must be one-dimensional and equally sized.")
    if not np.isclose(reference.sum(), 1.0) or not np.isclose(current.sum(), 1.0):
        raise ValueError("PSI distributions must each sum to one.")

    safe_reference = np.clip(reference, epsilon, None)
    safe_current = np.clip(current, epsilon, None)
    return float(
        np.sum((safe_current - safe_reference) * np.log(safe_current / safe_reference))
    )


def _profile_series(series: pd.Series, bins: int) -> dict[str, Any]:
    """Build a reusable numeric distribution profile."""

    values = series.to_numpy(dtype=float)
    cut_points = _quantile_cut_points(values, bins)
    return {
        "cut_points": cut_points,
        "reference_proportions": _distribution(values, cut_points),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
    }


def build_reference_profile(
    predictor: FraudPredictor,
    reference_data: pd.DataFrame,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Build the deployment monitoring reference from a valid reference window."""

    if bins < 2:
        raise ValueError("At least two requested bins are required.")
    features = predictor.prepare_features(reference_data, allow_extra_columns=True)
    predictions = predictor.predict_frame(reference_data, allow_extra_columns=True)
    drift_features = [
        feature for feature in predictor.feature_order if feature != "Time_hours"
    ]
    feature_profiles = {
        feature: _profile_series(features[feature], bins)
        for feature in drift_features
    }
    score_profile = _profile_series(predictions["fraud_score"], bins)

    return {
        "schema_version": MONITORING_SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "reference_rows": len(reference_data),
        "model_name": predictor.model_name,
        "decision_threshold": predictor.threshold,
        "raw_input_features": list(RAW_INPUT_FEATURES),
        "model_features": list(predictor.feature_order),
        "drift_features": drift_features,
        "reference_time_coverage": {
            "minimum_seconds": float(reference_data["Time"].min()),
            "maximum_seconds": float(reference_data["Time"].max()),
            "span_hours": float(
                (reference_data["Time"].max() - reference_data["Time"].min()) / 3600.0
            ),
        },
        "reference_review_rate": float(predictions["requires_review"].mean()),
        "feature_profiles": feature_profiles,
        "score_profile": score_profile,
        "performance_baseline": {
            metric: float(predictor.decision_lock["validation_operating_point"][metric])
            for metric in ("PR_AUC", "Precision", "Recall")
        },
        "performance_baseline_source": "locked_validation_operating_point",
    }


def save_json(payload: dict[str, Any], path: Path | str) -> None:
    """Save a monitoring artifact with deterministic readable formatting."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_to_native),
        encoding="utf-8",
    )


def load_reference_profile(path: Path | str) -> dict[str, Any]:
    """Load and minimally validate a monitoring reference profile."""

    profile_path = Path(path)
    if not profile_path.exists():
        raise FileNotFoundError(f"Monitoring reference profile was not found: {profile_path}")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if profile.get("schema_version") != MONITORING_SCHEMA_VERSION:
        raise ValueError("Unsupported monitoring reference schema version.")
    return profile


def inspect_data_quality(frame: pd.DataFrame) -> dict[str, Any]:
    """Inspect incoming raw data without silently repairing invalid values."""

    required = list(RAW_INPUT_FEATURES)
    duplicate_columns = frame.columns[frame.columns.duplicated()].tolist()
    missing_columns = [column for column in required if column not in frame.columns]
    extra_columns = [column for column in frame.columns if column not in required]
    available_required = [column for column in required if column in frame.columns]
    missing_cells = int(frame.loc[:, available_required].isna().sum().sum())
    duplicate_rows = int(frame.duplicated().sum()) if not duplicate_columns else None

    quality = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_required_columns": missing_columns,
        "duplicate_columns": duplicate_columns,
        "extra_columns": extra_columns,
        "missing_required_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
    }
    quality["passed"] = not (
        frame.empty or duplicate_columns or missing_columns or missing_cells
    )
    return quality


def _psi_status(value: float, thresholds: MonitoringThresholds) -> str:
    """Map a PSI value to an operational status."""

    if value >= thresholds.psi_alert:
        return "ALERT"
    if value >= thresholds.psi_warning:
        return "WARNING"
    return "PASS"


def _relative_change(current: float, reference: float) -> float | None:
    """Calculate relative change while handling a zero reference safely."""

    if reference == 0:
        return None
    return (current - reference) / reference


def _label_metrics(
    labels: pd.Series,
    scores: pd.Series,
    decisions: pd.Series,
) -> dict[str, float | int | str]:
    """Calculate delayed-label metrics when both target classes are present."""

    numeric_labels = pd.to_numeric(labels, errors="raise")
    unique_labels = sorted(numeric_labels.unique().tolist())
    if not set(unique_labels).issubset({0, 1}):
        raise InputValidationError("Monitoring labels must contain only 0 and 1.")
    if len(unique_labels) < 2:
        return {
            "status": "INSUFFICIENT_CLASSES",
            "labeled_rows": len(numeric_labels),
            "positive_labels": int(numeric_labels.sum()),
        }

    return {
        "status": "AVAILABLE",
        "labeled_rows": len(numeric_labels),
        "positive_labels": int(numeric_labels.sum()),
        "PR_AUC": float(average_precision_score(numeric_labels, scores)),
        "Precision": float(precision_score(numeric_labels, decisions, zero_division=0)),
        "Recall": float(recall_score(numeric_labels, decisions, zero_division=0)),
    }


def monitor_batch(
    predictor: FraudPredictor,
    reference_profile: dict[str, Any],
    current_data: pd.DataFrame,
    *,
    target_column: str = "Class",
    thresholds: MonitoringThresholds | None = None,
) -> dict[str, Any]:
    """Compare one transaction batch with the saved reference profile."""

    active_thresholds = thresholds or MonitoringThresholds()
    if reference_profile.get("model_name") != predictor.model_name:
        raise ValueError("Monitoring profile model does not match the loaded model.")
    if not np.isclose(
        float(reference_profile.get("decision_threshold")),
        predictor.threshold,
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Monitoring profile threshold does not match the loaded model.")

    data_quality = inspect_data_quality(current_data)
    features = predictor.prepare_features(current_data, allow_extra_columns=True)
    predictions = predictor.predict_frame(current_data, allow_extra_columns=True)
    alerts: list[dict[str, str]] = []
    drift_rows = []

    for feature in reference_profile["drift_features"]:
        profile = reference_profile["feature_profiles"][feature]
        current_proportions = _distribution(
            features[feature].to_numpy(dtype=float), profile["cut_points"]
        )
        psi = population_stability_index(
            profile["reference_proportions"], current_proportions
        )
        status = _psi_status(psi, active_thresholds)
        drift_rows.append({"feature": feature, "psi": psi, "status": status})
        if status != "PASS":
            alerts.append(
                {
                    "severity": status,
                    "category": "feature_drift",
                    "message": f"{feature} PSI is {psi:.4f}.",
                }
            )

    score_profile = reference_profile["score_profile"]
    current_score_proportions = _distribution(
        predictions["fraud_score"].to_numpy(dtype=float),
        score_profile["cut_points"],
    )
    score_psi = population_stability_index(
        score_profile["reference_proportions"], current_score_proportions
    )
    score_status = _psi_status(score_psi, active_thresholds)
    if score_status != "PASS":
        alerts.append(
            {
                "severity": score_status,
                "category": "score_drift",
                "message": f"Fraud-score PSI is {score_psi:.4f}.",
            }
        )

    current_review_rate = float(predictions["requires_review"].mean())
    reference_review_rate = float(reference_profile["reference_review_rate"])
    review_absolute_change = current_review_rate - reference_review_rate
    review_relative_change = _relative_change(current_review_rate, reference_review_rate)
    review_warning = (
        abs(review_absolute_change) >= active_thresholds.absolute_review_rate_warning
        and (
            review_relative_change is None
            or abs(review_relative_change)
            >= active_thresholds.relative_review_rate_warning
        )
    )
    if review_warning:
        alerts.append(
            {
                "severity": "WARNING",
                "category": "review_rate",
                "message": (
                    f"Review rate changed from {reference_review_rate:.3%} "
                    f"to {current_review_rate:.3%}."
                ),
            }
        )

    performance = None
    if target_column in current_data.columns:
        performance = _label_metrics(
            current_data[target_column],
            predictions["fraud_score"],
            predictions["predicted_class"],
        )
        if performance["status"] == "AVAILABLE":
            baseline = reference_profile["performance_baseline"]
            drop_limits = {
                "PR_AUC": active_thresholds.relative_pr_auc_drop_alert,
                "Precision": active_thresholds.relative_precision_drop_alert,
                "Recall": active_thresholds.relative_recall_drop_alert,
            }
            for metric, limit in drop_limits.items():
                relative_change = _relative_change(
                    float(performance[metric]), float(baseline[metric])
                )
                performance[f"{metric}_relative_change"] = relative_change
                if relative_change is not None and relative_change <= -limit:
                    alerts.append(
                        {
                            "severity": "ALERT",
                            "category": "performance",
                            "message": (
                                f"{metric} fell {abs(relative_change):.1%} below baseline."
                            ),
                        }
                    )

    overall_status = "PASS"
    if any(alert["severity"] == "ALERT" for alert in alerts):
        overall_status = "ALERT"
    elif alerts:
        overall_status = "WARNING"

    return {
        "schema_version": MONITORING_SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "overall_status": overall_status,
        "model_name": predictor.model_name,
        "decision_threshold": predictor.threshold,
        "thresholds": asdict(active_thresholds),
        "data_quality": data_quality,
        "time_coverage": {
            "minimum_seconds": float(current_data["Time"].min()),
            "maximum_seconds": float(current_data["Time"].max()),
            "span_hours": float(
                (current_data["Time"].max() - current_data["Time"].min()) / 3600.0
            ),
            "note": (
                "Absolute elapsed time is reported but excluded from PSI because "
                "later chronological batches must move forward."
            ),
        },
        "feature_drift": sorted(drift_rows, key=lambda row: row["psi"], reverse=True),
        "score_drift": {"psi": score_psi, "status": score_status},
        "review_rate": {
            "reference": reference_review_rate,
            "current": current_review_rate,
            "absolute_change": review_absolute_change,
            "relative_change": review_relative_change,
        },
        "performance": performance,
        "alerts": alerts,
    }
