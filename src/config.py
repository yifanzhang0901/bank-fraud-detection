"""Central configuration for model inference."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "final_fraud_model.joblib"
FEATURE_CONTRACT_PATH = PROJECT_ROOT / "reports" / "outputs" / "final_feature_contract.json"
DECISION_LOCK_PATH = PROJECT_ROOT / "reports" / "outputs" / "final_decision_lock.json"
FINAL_METADATA_PATH = PROJECT_ROOT / "reports" / "outputs" / "final_evaluation_metadata.json"

PCA_FEATURES = tuple(f"V{index}" for index in range(1, 29))
RAW_INPUT_FEATURES = ("Time", *PCA_FEATURES, "Amount")
ENGINEERED_FEATURES = ("Time_hours", "is_zero_amount")


@dataclass(frozen=True)
class RiskPolicy:
    """Translate model scores into display-oriented risk bands."""

    review_threshold: float
    medium_fraction: float = 0.5

    @property
    def medium_threshold(self) -> float:
        """Return the lower boundary of the medium-risk band."""

        return self.review_threshold * self.medium_fraction

    def classify(self, score: float) -> str:
        """Map a score to Low, Medium, or High risk."""

        if score >= self.review_threshold:
            return "High"
        if score >= self.medium_threshold:
            return "Medium"
        return "Low"
