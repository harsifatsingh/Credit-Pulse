from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from creditpulse.config import ModelSettings
from creditpulse.features import FeatureSpec, infer_feature_spec, transform_features


@dataclass
class LogisticRiskModel:
    weights: np.ndarray
    bias: float

    def predict_proba_matrix(self, matrix: np.ndarray) -> np.ndarray:
        logits = matrix @ self.weights + self.bias
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
        return np.asarray(probabilities, dtype=float)


@dataclass
class ModelBundle:
    model: LogisticRiskModel
    feature_spec: FeatureSpec
    threshold: float
    target: str = "target_default"

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba_matrix(transform_features(frame, self.feature_spec))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame) >= self.threshold).astype(int)

    @property
    def signature(self) -> dict[str, object]:
        return {
            "inputs": list(self.feature_spec.numeric + self.feature_spec.categorical),
            "outputs": ["default_probability", "risk_band", "decision"],
            "threshold": self.threshold,
            "target": self.target,
        }


def train_credit_model(
    frame: pd.DataFrame,
    numeric: tuple[str, ...],
    categorical: tuple[str, ...],
    settings: ModelSettings,
    target: str = "target_default",
) -> ModelBundle:
    if target not in frame.columns:
        raise ValueError(f"target column {target!r} not found")

    spec = infer_feature_spec(frame, numeric=numeric, categorical=categorical)
    x_matrix = transform_features(frame, spec)
    y = frame[target].astype(float).to_numpy()

    weights = np.zeros(x_matrix.shape[1], dtype=float)
    bias = 0.0
    n_rows = float(len(y))

    for _ in range(settings.epochs):
        logits = x_matrix @ weights + bias
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
        error = probabilities - y
        grad_w = (x_matrix.T @ error) / n_rows + settings.l2_penalty * weights
        grad_b = float(error.mean())
        weights -= settings.learning_rate * grad_w
        bias -= settings.learning_rate * grad_b

    return ModelBundle(
        model=LogisticRiskModel(weights=weights, bias=float(bias)),
        feature_spec=spec,
        threshold=settings.decision_threshold,
        target=target,
    )


def coefficient_importance(bundle: ModelBundle, top_n: int = 12) -> list[dict[str, float | str]]:
    pairs = zip(bundle.feature_spec.feature_names, bundle.model.weights, strict=True)
    ranked = sorted(pairs, key=lambda pair: abs(pair[1]), reverse=True)[:top_n]
    return [
        {"feature": feature, "coefficient": float(weight), "absolute_weight": float(abs(weight))}
        for feature, weight in ranked
    ]
