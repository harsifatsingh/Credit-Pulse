from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from creditpulse.config import GovernanceSettings
from creditpulse.metrics import binary_classification_metrics
from creditpulse.model import ModelBundle


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    observed: float | str
    threshold: float | str
    detail: str


@dataclass(frozen=True)
class GovernanceReport:
    gates: tuple[GateResult, ...]
    group_metrics: dict[str, dict[str, float]]
    drift: dict[str, float]

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self.gates)

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "gates": [gate.__dict__ for gate in self.gates],
            "group_metrics": self.group_metrics,
            "drift": self.drift,
        }


def validate_no_blocked_features(
    bundle: ModelBundle,
    blocked_columns: tuple[str, ...],
) -> GateResult:
    feature_inputs = set(bundle.feature_spec.numeric + bundle.feature_spec.categorical)
    blocked = sorted(feature_inputs.intersection(blocked_columns))
    return GateResult(
        name="blocked_feature_exclusion",
        passed=not blocked,
        observed=", ".join(blocked) if blocked else "none",
        threshold="no blocked columns in training signature",
        detail="Sensitive and identifier columns must stay out of the feature contract.",
    )


def group_fairness_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    group_column: str = "age_band",
) -> dict[str, dict[str, float]]:
    predictions = (probabilities >= threshold).astype(int)
    metrics: dict[str, dict[str, float]] = {}
    for group, index in frame.groupby(group_column).groups.items():
        idx = np.array(list(index))
        group_true = y_true[idx]
        group_pred = predictions[idx]
        tp = float(((group_pred == 1) & (group_true == 1)).sum())
        fp = float(((group_pred == 1) & (group_true == 0)).sum())
        fn = float(((group_pred == 0) & (group_true == 1)).sum())
        metrics[str(group)] = {
            "approval_rate": float((group_pred == 0).mean()),
            "tpr": tp / (tp + fn) if tp + fn else 0.0,
            "fpr": fp / max(float((group_true == 0).sum()), 1.0),
            "support": float(len(idx)),
        }
    return metrics


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    buckets: int = 10,
) -> float:
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(reference.astype(float), quantiles))
    if len(edges) < 3:
        return 0.0

    ref_counts, _ = np.histogram(reference.astype(float), bins=edges)
    cur_counts, _ = np.histogram(current.astype(float), bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_columns: tuple[str, ...],
) -> dict[str, float]:
    return {
        column: population_stability_index(reference[column], current[column])
        for column in numeric_columns
    }


def evaluate_governance(
    bundle: ModelBundle,
    validation_frame: pd.DataFrame,
    reference_frame: pd.DataFrame,
    settings: GovernanceSettings,
    group_column: str = "age_band",
) -> GovernanceReport:
    y_true = validation_frame[bundle.target].astype(int).to_numpy()
    probabilities = bundle.predict_proba(validation_frame)
    metrics = binary_classification_metrics(y_true, probabilities, bundle.threshold)
    groups = group_fairness_metrics(
        validation_frame,
        y_true,
        probabilities,
        bundle.threshold,
        group_column,
    )
    drift = drift_report(reference_frame, validation_frame, bundle.feature_spec.numeric)

    tpr_values = [entry["tpr"] for entry in groups.values()]
    approval_values = [entry["approval_rate"] for entry in groups.values()]
    max_tpr_gap = max(tpr_values) - min(tpr_values) if tpr_values else 0.0
    max_approval_gap = max(approval_values) - min(approval_values) if approval_values else 0.0
    max_psi = max(drift.values()) if drift else 0.0

    gates = (
        GateResult(
            name="minimum_auc",
            passed=metrics["auc"] >= settings.minimum_auc,
            observed=round(metrics["auc"], 4),
            threshold=settings.minimum_auc,
            detail="Model must clear minimum discrimination performance before packaging.",
        ),
        GateResult(
            name="group_tpr_gap",
            passed=max_tpr_gap <= settings.maximum_group_tpr_gap,
            observed=round(max_tpr_gap, 4),
            threshold=settings.maximum_group_tpr_gap,
            detail=f"True positive rate gap across {group_column} groups.",
        ),
        GateResult(
            name="group_approval_gap",
            passed=max_approval_gap <= settings.maximum_group_approval_gap,
            observed=round(max_approval_gap, 4),
            threshold=settings.maximum_group_approval_gap,
            detail=f"Approval rate gap across {group_column} groups.",
        ),
        GateResult(
            name="maximum_feature_psi",
            passed=max_psi <= settings.maximum_psi,
            observed=round(max_psi, 4),
            threshold=settings.maximum_psi,
            detail="Population stability index detects train/serve distribution shift.",
        ),
        validate_no_blocked_features(bundle, settings.blocked_training_columns),
    )
    return GovernanceReport(gates=gates, group_metrics=groups, drift=drift)
