"""Tests for immutable inference-artifact verification."""

from dataclasses import replace

import pytest

from src import FraudPredictor, PredictionArtifacts
import src.predict as prediction_module


def test_default_artifacts_load_with_locked_contract(predictor) -> None:
    """The released model must agree with all locked metadata."""

    assert predictor.model_name == "RF depth=10, leaf=20"
    assert predictor.threshold == pytest.approx(0.21980324031529788)
    assert len(predictor.feature_order) == 31
    assert predictor.feature_order[:2] == ("V1", "V2")
    assert predictor.feature_order[-3:] == ("Time_hours", "Amount", "is_zero_amount")


def test_missing_artifact_fails_before_prediction() -> None:
    """A missing required artifact must produce an explicit failure."""

    defaults = PredictionArtifacts()
    missing_model = defaults.model_path.with_name("model-that-does-not-exist.joblib")
    artifacts = replace(defaults, model_path=missing_model)
    with pytest.raises(FileNotFoundError, match="Required inference artifact"):
        FraudPredictor(artifacts)


def test_tampered_model_hash_is_rejected(monkeypatch) -> None:
    """The predictor must reject a model hash that differs from metadata."""

    monkeypatch.setattr(prediction_module, "_sha256_file", lambda path: "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256"):
        FraudPredictor()


def test_threshold_contract_mismatch_is_rejected(monkeypatch) -> None:
    """The serving threshold must match the pre-test decision lock."""

    defaults = PredictionArtifacts()
    original_loader = prediction_module._load_json

    def load_modified_contract(path):
        payload = original_loader(path)
        if path == defaults.feature_contract_path:
            payload["threshold"] = float(payload["threshold"]) + 0.01
        return payload

    monkeypatch.setattr(prediction_module, "_load_json", load_modified_contract)
    with pytest.raises(RuntimeError, match="Threshold differs"):
        FraudPredictor()
