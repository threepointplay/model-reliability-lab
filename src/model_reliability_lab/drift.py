"""Measure marginal distribution changes between source-order partitions."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from model_reliability_lab.data import SAFE_CATEGORICAL, SAFE_NUMERIC

CONTEXT_FEATURE = "euribor3m"


class NumericShift(TypedDict):
    ks: float | None
    train_median: float | None
    test_median: float | None
    train_n: int
    test_n: int


class CategoricalShift(TypedDict):
    total_variation: float
    train_share: dict[str, float]
    test_share: dict[str, float]


class Cdf(TypedDict):
    value: list[float]
    cumulative_share: list[float]


class Drift(TypedDict):
    numeric: dict[str, NumericShift]
    categorical: dict[str, CategoricalShift]
    euribor_cdf: dict[str, Cdf]


def _ecdf(values: pd.Series[float]) -> Cdf:
    points, counts = np.unique(values.to_numpy(dtype=float), return_counts=True)
    return {
        "value": points.tolist(),
        "cumulative_share": (counts.cumsum() / len(values)).tolist(),
    }


def compare_distributions(train: pd.DataFrame, test: pd.DataFrame) -> Drift:
    numeric: dict[str, NumericShift] = {}
    for name in (*SAFE_NUMERIC, CONTEXT_FEATURE):
        left, right = train[name], test[name]
        if name == "pdays":
            left, right = left[left.ne(999)], right[right.ne(999)]
        numeric[name] = {
            "ks": float(ks_2samp(left, right).statistic) if len(left) and len(right) else None,
            "train_median": float(left.median()) if len(left) else None,
            "test_median": float(right.median()) if len(right) else None,
            "train_n": len(left),
            "test_n": len(right),
        }

    categorical: dict[str, CategoricalShift] = {}
    for name in (*SAFE_CATEGORICAL, "pdays_recorded"):
        if name == "pdays_recorded":
            rates = [
                part["pdays"].ne(999).map({True: "recorded", False: "never"})
                for part in (train, test)
            ]
        else:
            rates = [part[name] for part in (train, test)]
        train_rates, test_rates = (part.value_counts(normalize=True) for part in rates)
        categories = sorted(set(train_rates.index) | set(test_rates.index))
        left_share = {str(key): float(train_rates.get(key, 0)) for key in categories}
        right_share = {str(key): float(test_rates.get(key, 0)) for key in categories}
        categorical[name] = {
            "total_variation": 0.5
            * sum(abs(left_share[key] - right_share[key]) for key in left_share),
            "train_share": left_share,
            "test_share": right_share,
        }

    return {
        "numeric": numeric,
        "categorical": categorical,
        "euribor_cdf": {
            "train": _ecdf(train[CONTEXT_FEATURE]),
            "test": _ecdf(test[CONTEXT_FEATURE]),
        },
    }
