"""Prediction interface for the saved fraud model."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from .config import (
    DECISION_LOCK_PATH,
    FEATURE_CONTRACT_PATH,
    FINAL_METADATA_PATH,
    MODEL_PATH,
    RiskPolicy,
)
from .validation import prepare_model_features


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a SHA-256 digest without loading the entire file into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    """Load a required JSON artifact."""

    if not path.exists():
        raise FileNotFoundError(f"Required inference artifact was not found: {path}")
    with path.open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


@dataclass(frozen=True)
class PredictionArtifacts:
    """Paths required to construct a verified predictor."""

    model_path: Path = MODEL_PATH
    feature_contract_path: Path = FEATURE_CONTRACT_PATH
    decision_lock_path: Path = DECISION_LOCK_PATH
    final_metadata_path: Path = FINAL_METADATA_PATH


class FraudPredictor:
    """Load, verify, and run the immutable final fraud model."""

    def __init__(self, artifacts: PredictionArtifacts | None = None) -> None:
        self.artifacts = artifacts or PredictionArtifacts()
        self._validate_artifact_paths()

        self.feature_contract = _load_json(self.artifacts.feature_contract_path)
        self.decision_lock = _load_json(self.artifacts.decision_lock_path)
        self.final_metadata = _load_json(self.artifacts.final_metadata_path)
        self.feature_order = tuple(self.feature_contract["feature_order"])
        self.threshold = float(self.feature_contract["threshold"])
        self.risk_policy = RiskPolicy(review_threshold=self.threshold)

        self._verify_contracts_before_loading_model()
        self.model = joblib.load(self.artifacts.model_path)
        self._verify_loaded_model()

    def _validate_artifact_paths(self) -> None:
        """Fail early when a required artifact path does not exist."""

        for path in (
            self.artifacts.model_path,
            self.artifacts.feature_contract_path,
            self.artifacts.decision_lock_path,
            self.artifacts.final_metadata_path,
        ):
            if not Path(path).exists():
                raise FileNotFoundError(f"Required inference artifact was not found: {path}")

    def _verify_contracts_before_loading_model(self) -> None:
        """Verify hashes, model identity, features, and the locked threshold."""

        model_hash = _sha256_file(self.artifacts.model_path)
        expected_hash = self.final_metadata["final_model_sha256"]
        if model_hash != expected_hash:
            raise RuntimeError("Final model SHA-256 does not match evaluation metadata.")

        if self.feature_contract["model"] != self.decision_lock["selected_model"]:
            raise RuntimeError("Model identity differs between inference artifacts.")
        if list(self.feature_order) != self.decision_lock["selected_features"]:
            raise RuntimeError("Feature order differs between inference artifacts.")
        if not np.isclose(
            self.threshold,
            float(self.decision_lock["selected_threshold"]),
            rtol=0,
            atol=1e-12,
        ):
            raise RuntimeError("Threshold differs between inference artifacts.")
        if self.final_metadata.get("test_results_used_for_tuning") is not False:
            raise RuntimeError("Final metadata does not confirm leakage-safe selection.")

    def _verify_loaded_model(self) -> None:
        """Check the fitted model interface and feature-name contract."""

        if not hasattr(self.model, "predict_proba"):
            raise TypeError("The final model must implement predict_proba.")
        if hasattr(self.model, "feature_names_in_"):
            fitted_order = tuple(self.model.feature_names_in_.tolist())
            if fitted_order != self.feature_order:
                raise RuntimeError("Fitted model feature order does not match the contract.")

    @property
    def model_name(self) -> str:
        """Return the saved model name."""

        return str(self.feature_contract["model"])

    def prepare_features(
        self,
        data: pd.DataFrame | pd.Series | Mapping,
        *,
        allow_extra_columns: bool = False,
    ) -> pd.DataFrame:
        """Validate raw input and build features in the exact fitted order."""

        return prepare_model_features(
            data,
            self.feature_order,
            allow_extra_columns=allow_extra_columns,
        )

    def predict_frame(
        self,
        data: pd.DataFrame | pd.Series | Mapping,
        *,
        allow_extra_columns: bool = False,
    ) -> pd.DataFrame:
        """Return fraud scores, locked decisions, and display risk bands."""

        features = self.prepare_features(
            data,
            allow_extra_columns=allow_extra_columns,
        )
        scores = self.model.predict_proba(features)[:, 1]
        predicted_class = (scores >= self.threshold).astype(np.int8)
        risk_levels = [self.risk_policy.classify(float(score)) for score in scores]

        return pd.DataFrame(
            {
                "fraud_score": scores,
                "predicted_class": predicted_class,
                "requires_review": predicted_class.astype(bool),
                "risk_level": risk_levels,
                "decision_threshold": self.threshold,
            },
            index=features.index,
        )

    def predict_one(self, transaction: Mapping | pd.Series) -> dict:
        """Predict one transaction and return a plain Python dictionary."""

        result = self.predict_frame(transaction)
        if len(result) != 1:
            raise ValueError("predict_one requires exactly one transaction.")
        row = result.iloc[0]
        return {
            "fraud_score": float(row["fraud_score"]),
            "predicted_class": int(row["predicted_class"]),
            "requires_review": bool(row["requires_review"]),
            "risk_level": str(row["risk_level"]),
            "decision_threshold": float(row["decision_threshold"]),
        }


def load_default_predictor() -> FraudPredictor:
    """Construct a predictor from the project's locked default artifacts."""

    return FraudPredictor()
