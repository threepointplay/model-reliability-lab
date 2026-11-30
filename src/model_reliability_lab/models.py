"""Model configurations and validation-based selection on fixed training fits."""

from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from model_reliability_lab.metrics import Labels, Probabilities
from model_reliability_lab.preprocessing import build_preprocessor

ModelName = Literal["dummy", "logistic", "hist_gradient_boosting"]
MODELS: tuple[ModelName, ...] = ("dummy", "logistic", "hist_gradient_boosting")
MODEL_LABELS = {
    "dummy": "Dummy (train prior)",
    "logistic": "Logistic regression",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "duration": "Logistic + duration (leakage)",
}
Parameters = dict[str, int | float | str | bool]
CANDIDATES: dict[ModelName, tuple[Parameters, ...]] = {
    "dummy": ({"strategy": "prior"},),
    "logistic": ({"C": 0.1, "max_iter": 1000}, {"C": 1.0, "max_iter": 1000}),
    "hist_gradient_boosting": tuple(
        {
            "max_leaf_nodes": leaves,
            "max_iter": 120,
            "min_samples_leaf": 30,
            "l2_regularization": 2.0,
            "early_stopping": False,
        }
        for leaves in (7, 15)
    ),
}


class CandidateScore(TypedDict):
    parameters: Parameters
    validation_ap: float


def make_model(
    name: ModelName, parameters: Parameters, seed: int, *, include_duration: bool = False
) -> Pipeline:
    classifiers = {
        "dummy": DummyClassifier,
        "logistic": LogisticRegression,
        "hist_gradient_boosting": HistGradientBoostingClassifier,
    }
    estimator = classifiers[name](**parameters, random_state=seed)
    return Pipeline(
        [("features", build_preprocessor(include_duration=include_duration)), ("model", estimator)]
    )


def positive_probability(model: Pipeline, features: pd.DataFrame) -> Probabilities:
    return np.asarray(model.predict_proba(features)[:, 1], dtype=np.float64)


def select_model(
    name: ModelName,
    train: pd.DataFrame,
    train_y: Labels,
    validation: pd.DataFrame,
    validation_y: Labels,
    seed: int,
) -> tuple[Pipeline, Parameters, list[CandidateScore]]:
    fitted = []
    scores: list[CandidateScore] = []
    for parameters in CANDIDATES[name]:
        model = make_model(name, parameters, seed).fit(train, train_y)
        fitted.append(model)
        ap = average_precision_score(validation_y, positive_probability(model, validation))
        scores.append({"parameters": parameters, "validation_ap": float(ap)})
    # Stable tie-breaking favors the first (more regularized/smaller) candidate.
    winner = int(np.argmax([candidate["validation_ap"] for candidate in scores]))
    return fitted[winner], scores[winner]["parameters"], scores
