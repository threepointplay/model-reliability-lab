"""Sigmoid calibration of a frozen model's log odds."""

from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from model_reliability_lab.metrics import Labels, Probabilities
from model_reliability_lab.models import positive_probability

CALIBRATION_BINS = 10
LOGIT_CLIP = 1e-6


class ReliabilityBin(TypedDict):
    mean_probability: float
    observed_rate: float
    count: int


def _log_odds(probabilities: Probabilities) -> Probabilities:
    return np.asarray(logit(np.clip(probabilities, LOGIT_CLIP, 1 - LOGIT_CLIP))).reshape(-1, 1)


def fit_sigmoid(
    model: Pipeline, calibration: pd.DataFrame, calibration_y: Labels, seed: int
) -> LogisticRegression:
    scores = positive_probability(model, calibration)
    return LogisticRegression(penalty=None, random_state=seed).fit(_log_odds(scores), calibration_y)


def apply_sigmoid(calibrator: LogisticRegression, probabilities: Probabilities) -> Probabilities:
    return np.asarray(calibrator.predict_proba(_log_odds(probabilities))[:, 1], dtype=np.float64)


def reliability_bins(y: Labels, probabilities: Probabilities) -> list[ReliabilityBin]:
    """Summarize occupied equal-width bins, including probability 1 in the last bin."""
    bin_ids = np.minimum((probabilities * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    result: list[ReliabilityBin] = []
    for bin_id in np.unique(bin_ids):
        selected = bin_ids == bin_id
        result.append(
            {
                "mean_probability": float(probabilities[selected].mean()),
                "observed_rate": float(y[selected].mean()),
                "count": int(selected.sum()),
            }
        )
    return result
