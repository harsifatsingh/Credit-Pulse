from __future__ import annotations

import numpy as np


def binary_classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    tp = float(((predictions == 1) & (y_true == 1)).sum())
    tn = float(((predictions == 0) & (y_true == 0)).sum())
    fp = float(((predictions == 1) & (y_true == 0)).sum())
    fn = float(((predictions == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1.0),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": roc_auc_score(y_true, probabilities),
        "positive_rate": float(predictions.mean()),
    }


def roc_auc_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute AUC from ranks, avoiding an optional sklearn dependency in core tests."""
    y_true = y_true.astype(int)
    positives = y_true == 1
    negatives = y_true == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(probabilities)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(probabilities) + 1)
    sum_positive_ranks = float(ranks[positives].sum())
    auc = (sum_positive_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)

