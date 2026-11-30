"""Run both evaluation protocols and build a reporting-ready result."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from platform import platform, python_version
from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from model_reliability_lab.bootstrap import CONFIDENCE, Interval, paired_intervals
from model_reliability_lab.calibration import (
    CALIBRATION_BINS,
    LOGIT_CLIP,
    ReliabilityBin,
    apply_sigmoid,
    fit_sigmoid,
    reliability_bins,
)
from model_reliability_lab.data import (
    ECONOMIC,
    SAFE_CATEGORICAL,
    SAFE_NUMERIC,
    SCHEDULE,
    SOURCE,
    TARGET,
    load_data,
)
from model_reliability_lab.drift import Drift, compare_distributions
from model_reliability_lab.metrics import (
    Labels,
    PRCurve,
    Probabilities,
    Scores,
    choose_threshold,
    evaluate,
    pr_curve,
)
from model_reliability_lab.models import (
    MODELS,
    CandidateScore,
    Parameters,
    make_model,
    positive_probability,
    select_model,
)
from model_reliability_lab.splitting import PARTITION_PERCENTAGES, RowIndices, split_rows

DEFAULT_SEED = 42
DEFAULT_REPLICATES = 1_000
SCHEMA_VERSION = 1
COMPARISONS = {
    "Logistic minus dummy": ("logistic", "dummy"),
    "Boosting minus dummy": ("hist_gradient_boosting", "dummy"),
    "Boosting minus logistic": ("hist_gradient_boosting", "logistic"),
    "Duration minus safe logistic": ("duration", "logistic"),
}
DEPENDENCIES = (
    "model-reliability-lab",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "threadpoolctl",
    "joblib",
)

XY = tuple[pd.DataFrame, Labels]


class DatasetInfo(TypedDict):
    file: str
    sha256: str
    source: str
    rows: int
    positives: int
    positive_rate: float


class PartitionInfo(TypedDict):
    rows: int
    positives: int
    positive_rate: float
    first_source_row: int
    last_source_row: int
    row_positions_sha256: str


class CalibrationResult(TypedDict):
    scores: Scores
    slope: float
    intercept: float
    raw_bins: list[ReliabilityBin]
    sigmoid_bins: list[ReliabilityBin]


class ModelResult(TypedDict):
    selected_parameters: Parameters
    candidates: list[CandidateScore]
    raw: Scores
    calibration: CalibrationResult | None


class ProtocolResult(TypedDict):
    partitions: dict[str, PartitionInfo]
    models: dict[str, ModelResult]


class HoldoutSlice(TypedDict):
    partition: PartitionInfo
    models: dict[str, Scores]


class ExperimentResult(TypedDict):
    schema_version: int
    configuration: dict[str, object]
    environment: dict[str, str]
    dataset: DatasetInfo
    chronological: ProtocolResult
    random: ProtocolResult
    chronological_slices: list[HoldoutSlice]
    precision_recall: dict[str, PRCurve]
    confidence_intervals: dict[str, dict[str, Interval]]
    distribution_shift: Drift


@dataclass(frozen=True)
class SigmoidFit:
    estimator: LogisticRegression
    threshold: float


@dataclass(frozen=True)
class ModelFit:
    estimator: Pipeline
    parameters: Parameters
    candidates: list[CandidateScore]
    threshold: float
    sigmoid: SigmoidFit | None = None


def _fit_models(
    train: XY, calibration: XY, validation: XY, seed: int, *, with_leakage: bool
) -> dict[str, ModelFit]:
    fits: dict[str, ModelFit] = {}
    for name in MODELS:
        model, parameters, candidates = select_model(name, *train, *validation, seed)
        raw = positive_probability(model, validation[0])
        sigmoid = None
        if name != "dummy":
            calibrator = fit_sigmoid(model, *calibration, seed)
            calibrated = apply_sigmoid(calibrator, raw)
            sigmoid = SigmoidFit(calibrator, choose_threshold(validation[1], calibrated))
        fits[name] = ModelFit(
            model, parameters, candidates, choose_threshold(validation[1], raw), sigmoid
        )

    if with_leakage:
        parameters = fits["logistic"].parameters
        model = make_model("logistic", parameters, seed, include_duration=True).fit(*train)
        validation_scores = positive_probability(model, validation[0])
        threshold = choose_threshold(validation[1], validation_scores)
        fits["duration"] = ModelFit(model, parameters, [], threshold)
    return fits


def _score_models(
    fits: dict[str, ModelFit], test: XY
) -> tuple[dict[str, ModelResult], dict[str, Probabilities]]:
    features, y = test
    models: dict[str, ModelResult] = {}
    predictions = {}
    for name, fit in fits.items():
        raw = positive_probability(fit.estimator, features)
        predictions[name] = raw
        calibration: CalibrationResult | None = None
        if fit.sigmoid is not None:
            sigmoid = fit.sigmoid
            adjusted = apply_sigmoid(sigmoid.estimator, raw)
            calibration = {
                "scores": evaluate(y, adjusted, sigmoid.threshold),
                "slope": float(sigmoid.estimator.coef_[0, 0]),
                "intercept": float(sigmoid.estimator.intercept_[0]),
                "raw_bins": reliability_bins(y, raw),
                "sigmoid_bins": reliability_bins(y, adjusted),
            }
        models[name] = {
            "selected_parameters": fit.parameters,
            "candidates": fit.candidates,
            "raw": evaluate(y, raw, fit.threshold),
            "calibration": calibration,
        }
    return models, predictions


def _xy(frame: pd.DataFrame) -> XY:
    return frame.drop(columns=TARGET), frame[TARGET].to_numpy(dtype=np.int8)


def _partition_info(rows: RowIndices, y: Labels) -> PartitionInfo:
    return {
        "rows": len(rows),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "first_source_row": int(rows[0]),
        "last_source_row": int(rows[-1]),
        "row_positions_sha256": sha256(rows.astype("<i8").tobytes()).hexdigest(),
    }


def _holdout_slices(
    rows: RowIndices,
    y: Labels,
    predictions: dict[str, Probabilities],
    fits: dict[str, ModelFit],
) -> list[HoldoutSlice]:
    midpoint = len(rows) // 2
    result: list[HoldoutSlice] = []
    for section in (slice(None, midpoint), slice(midpoint, None)):
        labels = y[section]
        scores: dict[str, Scores] = (
            {
                name: evaluate(labels, predictions[name][section], fits[name].threshold)
                for name in MODELS
            }
            if np.unique(labels).size == 2
            else {}
        )
        result.append({"partition": _partition_info(rows[section], labels), "models": scores})
    return result


def run_experiment(
    path: Path, *, seed: int = DEFAULT_SEED, replicates: int = DEFAULT_REPLICATES
) -> ExperimentResult:
    if not 0 <= seed <= 2**32 - 1 or replicates < 1:
        raise ValueError("Seed must be in [0, 2^32 - 1] and bootstrap replicates must be positive")
    raw = path.read_bytes()
    frame = load_data(BytesIO(raw))
    protocols: dict[str, ProtocolResult] = {}
    curves: dict[str, PRCurve] = {}
    intervals: dict[str, dict[str, Interval]] = {}
    temporal_slices: list[HoldoutSlice] = []
    # Bound native workers for stable execution and avoid OpenMP oversubscription.
    with threadpool_limits(limits=1):
        for method in ("chronological", "random"):
            parts = split_rows(len(frame), method, seed)
            sampled = {name: frame.iloc[indices] for name, indices in parts.items()}
            for name in ("train", "calibration", "validation"):
                if sampled[name][TARGET].nunique() != 2:
                    raise ValueError(f"The {method} {name} partition requires both target classes")
            primary = method == "chronological"
            train, calibration, validation = (
                _xy(sampled[name]) for name in ("train", "calibration", "validation")
            )
            fitted = _fit_models(train, calibration, validation, seed, with_leakage=primary)

            test = _xy(sampled["test"])
            if np.unique(test[1]).size != 2:
                raise ValueError(f"The {method} test partition requires both target classes")
            scores, predictions = _score_models(fitted, test)
            summaries = {
                name: _partition_info(indices, sampled[name][TARGET].to_numpy(dtype=np.int8))
                for name, indices in parts.items()
            }
            protocols[method] = {"partitions": summaries, "models": scores}
            if primary:
                temporal_slices = _holdout_slices(parts.test, test[1], predictions, fitted)
                curves = {name: pr_curve(test[1], p) for name, p in predictions.items()}
                intervals = paired_intervals(
                    test[1], predictions, COMPARISONS, replicates=replicates, seed=seed
                )
                drift = compare_distributions(train[0], test[0])

    return {
        "schema_version": SCHEMA_VERSION,
        "configuration": {
            "seed": seed,
            "split_percentages": PARTITION_PERCENTAGES,
            "chronological_slices": "Two consecutive test halves by source position",
            "model_selection": "Maximum raw validation AP, first candidate breaks ties",
            "threshold": "Maximum validation F1, higher cutoff wins ties, positive at p >= cutoff",
            "safe_features": [*SAFE_NUMERIC, *SAFE_CATEGORICAL],
            "excluded_features": {
                "current_call": ["duration", *SCHEDULE],
                "economic": list(ECONOMIC),
            },
            "bootstrap_replicates": replicates,
            "confidence_level": CONFIDENCE,
            "calibration": {
                "method": "Unpenalized sigmoid on log odds",
                "bins": CALIBRATION_BINS,
                "clip": LOGIT_CLIP,
            },
            "native_threads": 1,
        },
        "environment": {
            "python": python_version(),
            "platform": platform(),
            **{name: version(name) for name in DEPENDENCIES},
        },
        "dataset": {
            "file": path.name,
            "sha256": sha256(raw).hexdigest(),
            "source": SOURCE,
            "rows": len(frame),
            "positives": int(frame[TARGET].sum()),
            "positive_rate": float(frame[TARGET].mean()),
        },
        "chronological": protocols["chronological"],
        "random": protocols["random"],
        "chronological_slices": temporal_slices,
        "precision_recall": curves,
        "confidence_intervals": intervals,
        "distribution_shift": drift,
    }
