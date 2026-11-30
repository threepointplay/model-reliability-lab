"""Paired percentile intervals for differences in held-out ranking metrics."""

from collections.abc import Mapping
from typing import TypedDict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model_reliability_lab.metrics import Labels, Probabilities

CONFIDENCE = 0.95


class Interval(TypedDict):
    difference: float
    lower: float | None
    upper: float | None
    valid_replicates: int
    skipped_replicates: int


def paired_intervals(
    y: Labels,
    predictions: Mapping[str, Probabilities],
    comparisons: Mapping[str, tuple[str, str]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, dict[str, Interval]]:
    """Use the same sampled row positions for every model, without refitting."""
    if replicates < 1 or np.unique(y).size != 2:
        raise ValueError("Bootstrap requires both classes and at least one replicate")
    metrics = {"average_precision": average_precision_score, "roc_auc": roc_auc_score}
    differences: dict[str, dict[str, list[float]]] = {
        name: {metric: [] for metric in metrics} for name in comparisons
    }
    rng = np.random.default_rng(seed)
    skipped = 0
    for _ in range(replicates):
        rows = rng.integers(0, len(y), size=len(y))
        sample_y = y[rows]
        if sample_y.min() == sample_y.max():
            skipped += 1
            continue
        for metric, score in metrics.items():
            sampled = {name: score(sample_y, values[rows]) for name, values in predictions.items()}
            for name, (candidate, reference) in comparisons.items():
                differences[name][metric].append(sampled[candidate] - sampled[reference])

    tail = (1 - CONFIDENCE) / 2
    results: dict[str, dict[str, Interval]] = {name: {} for name in comparisons}
    for metric, score in metrics.items():
        observed = {name: score(y, values) for name, values in predictions.items()}
        for name, (candidate, reference) in comparisons.items():
            draws = differences[name][metric]
            limits = np.quantile(draws, [tail, 1 - tail]).tolist() if draws else [None, None]
            results[name][metric] = {
                "difference": float(observed[candidate] - observed[reference]),
                "lower": limits[0],
                "upper": limits[1],
                "valid_replicates": len(draws),
                "skipped_replicates": skipped,
            }
    return results
