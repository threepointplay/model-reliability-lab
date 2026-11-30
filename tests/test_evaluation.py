import numpy as np
import pandas as pd
import pytest

from model_reliability_lab.bootstrap import paired_intervals
from model_reliability_lab.calibration import reliability_bins
from model_reliability_lab.drift import compare_distributions
from model_reliability_lab.metrics import choose_threshold, evaluate


def test_binary_metrics_and_inclusive_threshold() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.1, 0.8, 0.3, 0.9])
    result = evaluate(y, p, 0.8)
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["precision"] == result["recall"] == result["f1"] == 0.5
    assert result["brier"] == pytest.approx(0.2875)
    assert result["log_loss"] == pytest.approx(-np.log(0.9 * 0.2 * 0.3 * 0.9) / 4)


def test_threshold_picks_larger_cutoff_on_f1_tie() -> None:
    y = np.array([1, 0, 0, 1], dtype=np.int8)
    assert choose_threshold(y, np.array([0.1, 0.2, 0.3, 0.4])) == 0.4


def test_bootstrap_pairs_samples_and_skips_single_class_draws() -> None:
    y = np.array([0, 1], dtype=np.int8)
    p = np.array([0.1, 0.7])
    predictions = {"candidate": p, "same": p.copy(), "reversed": p[::-1]}
    comparisons = {"paired": ("candidate", "same"), "lift": ("candidate", "reversed")}
    result = paired_intervals(y, predictions, comparisons, replicates=80, seed=0)
    assert result == paired_intervals(y, predictions, comparisons, replicates=80, seed=0)
    for metric, interval in result["paired"].items():
        assert interval["difference"] == interval["lower"] == interval["upper"] == 0
        assert 0 < interval["skipped_replicates"] < 80
        assert interval["valid_replicates"] + interval["skipped_replicates"] == 80
        assert result["lift"][metric]["difference"] == (1 if metric == "roc_auc" else 0.5)
    none = paired_intervals(y, predictions, comparisons, replicates=1, seed=0)
    assert none["paired"]["roc_auc"]["valid_replicates"] == 0
    assert none["paired"]["roc_auc"]["lower"] is None
    with pytest.raises(ValueError, match="both classes"):
        paired_intervals(y[:1], {"candidate": p[:1]}, {}, replicates=1, seed=0)


def test_reliability_bins_count_endpoints_and_omit_empty_bins() -> None:
    y = np.array([0, 1, 1, 0], dtype=np.int8)
    p = np.array([0.0, 0.04, 0.9, 1.0])
    assert reliability_bins(y, p) == [
        {"mean_probability": 0.02, "observed_rate": 0.5, "count": 2},
        {"mean_probability": 0.95, "observed_rate": 0.5, "count": 2},
    ]


def test_drift_measures_unseen_categories_and_sentinel_coverage(bank_frame: pd.DataFrame) -> None:
    train = bank_frame.iloc[:120]
    test = bank_frame.iloc[140:].assign(poutcome="success")
    drift = compare_distributions(train, test)
    assert drift["numeric"]["euribor3m"]["ks"] == 1
    assert drift["numeric"]["pdays"]["ks"] is None
    assert drift["numeric"]["pdays"]["train_n"] == 0
    assert drift["numeric"]["pdays"]["test_median"] == 5
    assert drift["categorical"]["poutcome"]["total_variation"] == 1
    assert drift["categorical"]["poutcome"]["train_share"]["success"] == 0
    assert drift["categorical"]["pdays_recorded"]["test_share"]["recorded"] > 0
    assert drift["euribor_cdf"]["test"]["cumulative_share"][-1] == 1
