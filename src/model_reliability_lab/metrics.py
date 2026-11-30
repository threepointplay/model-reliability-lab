"""Binary classification scores and a validation-only operating threshold."""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

Labels = NDArray[np.int8]
Probabilities = NDArray[np.float64]


class Scores(TypedDict):
    roc_auc: float
    average_precision: float
    precision: float
    recall: float
    f1: float
    brier: float
    log_loss: float
    threshold: float
    confusion_matrix: list[list[int]]


class PRCurve(TypedDict):
    precision: list[float]
    recall: list[float]


def choose_threshold(y: Labels, probabilities: Probabilities) -> float:
    """Maximize positive-class F1, resolving ties in favor of the higher cutoff."""
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    # The final point of the precision-recall curve has no associated threshold.
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0
    )
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def evaluate(y: Labels, probabilities: Probabilities, threshold: float) -> Scores:
    predictions = probabilities >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
    }


def pr_curve(y: Labels, probabilities: Probabilities) -> PRCurve:
    precision, recall, _ = precision_recall_curve(y, probabilities, drop_intermediate=True)
    return {"precision": precision.tolist(), "recall": recall.tolist()}
