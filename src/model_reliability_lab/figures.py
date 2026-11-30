"""Render static figures from the saved aggregate results."""

from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from model_reliability_lab.experiment import ExperimentResult
from model_reliability_lab.models import MODEL_LABELS

INK = "#172b45"
BLUE = "#2464a8"
TEAL = "#008477"
ORANGE = "#b75026"
MUTED = "#627488"
GRID = "#dbe5ef"
STYLE = {
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "axes.axisbelow": True,
    "legend.frameon": False,
}


def _format_axis(axis: Axes, xlabel: str, ylabel: str) -> None:
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.grid(axis="y", linewidth=0.7)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))


def _precision_recall(result: ExperimentResult, output: Path) -> None:
    figure = Figure(figsize=(8.5, 4.6), layout="constrained")
    axis = figure.subplots()
    model_results = result["chronological"]["models"]
    baseline = result["chronological"]["partitions"]["test"]["positive_rate"]
    axis.axhline(baseline, color=MUTED, linestyle=":", label=f"Dummy / prevalence ({baseline:.3f})")
    for name, color, style in (
        ("logistic", BLUE, "-"),
        ("hist_gradient_boosting", TEAL, "-"),
        ("duration", ORANGE, "--"),
    ):
        curve = result["precision_recall"][name]
        ap = model_results[name]["raw"]["average_precision"]
        axis.step(
            curve["recall"],
            curve["precision"],
            where="post",
            color=color,
            linestyle=style,
            linewidth=1.8,
            label=f"{MODEL_LABELS[name]} ({ap:.3f})",
        )
    axis.set(xlim=(0, 1), ylim=(0, 1.03), title="Precision and recall on the chronological holdout")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    _format_axis(axis, "Recall", "Precision")
    axis.legend(loc="upper right", title="Average precision")
    figure.savefig(output / "precision-recall.png", dpi=150)


def _calibration(result: ExperimentResult, output: Path) -> None:
    figure = Figure(figsize=(8.5, 4.5), layout="constrained")
    figure.suptitle("Probability reliability on the chronological holdout", weight="bold")
    for axis, name in zip(
        figure.subplots(1, 2, sharex=True, sharey=True),
        ("logistic", "hist_gradient_boosting"),
        strict=True,
    ):
        axis.plot([0, 1], [0, 1], color=MUTED, linestyle=":", label="Perfect agreement")
        calibration = result["chronological"]["models"][name]["calibration"]
        if calibration is None:
            raise ValueError(f"Missing calibration results for {name}")
        for bins, label, color, marker in (
            (calibration["raw_bins"], "Raw", BLUE, "o"),
            (calibration["sigmoid_bins"], "Sigmoid", ORANGE, "s"),
        ):
            x = [point["mean_probability"] for point in bins]
            y = [point["observed_rate"] for point in bins]
            sizes = [12 + np.sqrt(point["count"]) for point in bins]
            axis.plot(x, y, color=color, linewidth=1.3, alpha=0.75)
            axis.scatter(x, y, s=sizes, color=color, marker=marker, label=label, zorder=3)
        axis.set(xlim=(0, 1), ylim=(0, 1), title=MODEL_LABELS[name])
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        _format_axis(axis, "Mean predicted probability", "Observed subscription rate")
        axis.label_outer()
    figure.axes[0].legend(loc="upper left", fontsize=8)
    figure.savefig(output / "calibration.png", dpi=150)


def _shift(result: ExperimentResult, output: Path) -> None:
    figure = Figure(figsize=(8.5, 4.2), layout="constrained")
    figure.suptitle("Feature distributions across source-order partitions", weight="bold")
    outcomes, context = figure.subplots(1, 2)
    drift = result["distribution_shift"]
    previous = drift["categorical"]["poutcome"]
    categories = list(previous["train_share"])
    x = np.arange(len(categories))
    cdfs = drift["euribor_cdf"]
    low = min(cdf["value"][0] for cdf in cdfs.values())
    high = max(cdf["value"][-1] for cdf in cdfs.values())
    pad = max((high - low) * 0.025, 0.05)
    for name, label, color, offset in (
        ("train", "Training", BLUE, -0.19),
        ("test", "Later holdout", ORANGE, 0.19),
    ):
        shares = previous["train_share"] if name == "train" else previous["test_share"]
        outcomes.bar(
            x + offset, [shares[key] for key in categories], width=0.36, color=color, label=label
        )
        cdf = cdfs[name]
        context.step(
            [low - pad, *cdf["value"], high + pad],
            [0, *cdf["cumulative_share"], 1],
            where="post",
            linewidth=2,
            color=color,
            label=label,
        )
    outcomes.set(ylim=(0, 1), title="Prior campaign outcome")
    outcomes.set_xticks(x, categories)
    _format_axis(outcomes, "Recorded outcome", "Share of rows")
    outcomes.legend(loc="upper left", fontsize=8)
    context.set(ylim=(0, 1), title="Euribor (context only)")
    _format_axis(context, "Three-month Euribor rate (%)", "Cumulative share of rows")
    context.legend(loc="center", fontsize=8)
    figure.savefig(output / "distribution-shift.png", dpi=150)


def render_figures(result: ExperimentResult, output: Path) -> None:
    with rc_context(STYLE):
        _precision_recall(result, output)
        _calibration(result, output)
        _shift(result, output)
