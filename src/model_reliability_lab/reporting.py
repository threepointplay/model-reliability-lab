"""Write a portable Markdown report and accompanying figures from metrics JSON."""

import json
from pathlib import Path
from textwrap import dedent
from typing import cast

from model_reliability_lab.data import SOURCE_SHA256
from model_reliability_lab.experiment import SCHEMA_VERSION, ExperimentResult
from model_reliability_lab.figures import render_figures
from model_reliability_lab.metrics import Scores
from model_reliability_lab.models import MODEL_LABELS, MODELS


def _performance_row(label: str, score: Scores) -> str:
    (tn, fp), (fn, tp) = score["confusion_matrix"]
    return (
        f"| {label} | {score['roc_auc']:.3f} | {score['average_precision']:.3f} | "
        f"{score['precision']:.3f} | {score['recall']:.3f} | {score['f1']:.3f} | "
        f"{score['log_loss']:.3f} | {score['brier']:.3f} | {score['threshold']:.6f} | "
        f"{tn:,} / {fp:,} / {fn:,} / {tp:,} |"
    )


def _performance(result: ExperimentResult) -> str:
    temporal, random = result["chronological"], result["random"]
    models = temporal["models"]
    test = temporal["partitions"]["test"]
    leader = max(MODELS, key=lambda name: models[name]["raw"]["average_precision"])
    best = models[leader]["raw"]
    baseline = models["dummy"]["raw"]
    safe, leaked = models["logistic"]["raw"], models["duration"]["raw"]
    lines = [
        "## Chronological holdout",
        "",
        f"The last {test['rows']:,} rows contained {test['positives']:,} subscriptions "
        f"({test['positive_rate']:.2%}). {MODEL_LABELS[leader]} had the highest pre-contact "
        f"average precision at **{best['average_precision']:.3f}**, compared with "
        f"**{baseline['average_precision']:.3f}** for the dummy model.",
        "",
        "| Model | ROC-AUC | AP | Precision | Recall | F1 | Log loss | Brier | Cutoff | "
        "TN / FP / FN / TP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(_performance_row(MODEL_LABELS[name], models[name]["raw"]) for name in MODELS),
        "",
        "Average precision (AP) summarizes precision across recall levels. The dummy scores "
        "every row with the training subscription rate, so its holdout AP equals holdout "
        "prevalence. A never-positive classifier can achieve high accuracy with zero recall "
        "when most customers decline. Even a useful ranking may yield low precision at a "
        "high-recall cutoff. Log loss and Brier score reward accurate probabilities, with lower "
        "values preferred. Classifications use the unrounded cutoff recorded in `metrics.json`.",
        "",
        "![Precision-recall curves for the pre-contact models and duration comparison]"
        "(precision-recall.png)",
        "",
        "## Current-call duration and leakage",
        "",
        "The duration pipeline adds one standardized column to logistic regression, using the "
        "same training rows, holdout rows and selected regularization. Its cutoff uses the same "
        "validation procedure. Measuring duration requires the call, which makes these scores "
        "unsuitable for pre-contact evaluation.",
        "",
        "| Model | ROC-AUC | AP | Precision | Recall | F1 | Log loss | Brier | Cutoff | "
        "TN / FP / FN / TP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _performance_row(MODEL_LABELS["logistic"], safe),
        _performance_row(MODEL_LABELS["duration"], leaked),
        "",
        "Adding duration changed AP by "
        f"**{leaked['average_precision'] - safe['average_precision']:+.3f}** "
        f"and ROC-AUC by **{leaked['roc_auc'] - safe['roc_auc']:+.3f}** on the same rows.",
        "",
        "## Chronological versus random evaluation",
        "",
        f"The seeded random holdout had {random['partitions']['test']['positive_rate']:.2%} "
        f"subscriptions, compared with {test['positive_rate']:.2%} in the chronological holdout. "
        "Compare AP to the respective dummy baseline because AP depends on prevalence. "
        "The protocols also use different training populations and test populations, so their "
        "score differences cannot isolate the effect of time ordering.",
        "",
        "| Model | Chronological ROC-AUC | Random ROC-AUC | Chronological AP | Random AP | "
        "Chronological F1 | Random F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in MODELS:
        left, right = models[name]["raw"], random["models"][name]["raw"]
        lines.append(
            f"| {MODEL_LABELS[name]} | {left['roc_auc']:.3f} | {right['roc_auc']:.3f} | "
            f"{left['average_precision']:.3f} | {right['average_precision']:.3f} | "
            f"{left['f1']:.3f} | {right['f1']:.3f} |"
        )
    return "\n".join(lines)


def _calibration(result: ExperimentResult) -> str:
    lines = [
        "## Calibration on the chronological holdout",
        "",
        "The sigmoid maps the frozen model's log odds to an adjusted probability. The plot uses "
        "occupied equal-width bins. Larger markers represent more cases. Points above the diagonal "
        "show underprediction of the observed rate, and points below show overprediction.",
        "",
        "| Model | Brier raw | Brier sigmoid | Δ Brier | Log loss raw | Log loss sigmoid | "
        "Δ Log loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("logistic", "hist_gradient_boosting"):
        fitted = result["chronological"]["models"][name]
        raw, calibration = fitted["raw"], fitted["calibration"]
        if calibration is None:
            raise ValueError(f"Missing calibration results for {name}")
        adjusted = calibration["scores"]
        brier_delta = adjusted["brier"] - raw["brier"]
        log_delta = adjusted["log_loss"] - raw["log_loss"]
        lines.append(
            f"| {MODEL_LABELS[name]} | {raw['brier']:.4f} | {adjusted['brier']:.4f} | "
            f"{brier_delta:+.4f} | {raw['log_loss']:.4f} | {adjusted['log_loss']:.4f} | "
            f"{log_delta:+.4f} |"
        )
    lines.extend(["", "![Reliability plots for both trainable models](calibration.png)"])
    return "\n".join(lines)


def _uncertainty(result: ExperimentResult) -> str:
    config = result["configuration"]
    lines = [
        "## Paired bootstrap uncertainty",
        "",
        f"Each of {config['bootstrap_replicates']} draws resamples chronological holdout rows "
        "with replacement and applies the same rows to both models. The intervals are 95% "
        "percentile intervals for the candidate-minus-reference score. Single-class draws are "
        "discarded for both ranking metrics. These are descriptive estimates conditional on the "
        "fitted models and this split, with no hypothesis tests or multiplicity adjustment.",
        "",
        "| Comparison | Metric | Observed Δ | 95% interval | Valid draws | Skipped |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for comparison, intervals in result["confidence_intervals"].items():
        for name, interval in intervals.items():
            lower, upper = interval["lower"], interval["upper"]
            bounds = (
                f"[{lower:+.3f}, {upper:+.3f}]"
                if lower is not None and upper is not None
                else "Unavailable"
            )
            label = "AP" if name == "average_precision" else "ROC-AUC"
            lines.append(
                f"| {comparison} | {label} | {interval['difference']:+.3f} | {bounds} | "
                f"{interval['valid_replicates']:,} | {interval['skipped_replicates']:,} |"
            )
    return "\n".join(lines)


def _number(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value:.3f}"


def _shift(result: ExperimentResult) -> str:
    drift = result["distribution_shift"]
    lines = [
        "## Distribution shift",
        "",
        "The KS statistic is the largest absolute gap between two empirical cumulative "
        "distributions. Total variation is half the sum of absolute differences in category "
        "shares. "
        "Both range from zero for identical empirical distributions to one when the "
        "distributions are fully separated. "
        "The `pdays` comparison uses recorded days only, with coverage shown separately.",
        "",
        "| Numeric feature | Training median | Holdout median | KS | Rows compared "
        "(train / holdout) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in drift["numeric"].items():
        lines.append(
            f"| `{name}` | {_number(row['train_median'])} | {_number(row['test_median'])} | "
            f"{_number(row['ks'])} | {row['train_n']:,} / {row['test_n']:,} |"
        )
    lines.extend(["", "| Categorical feature | Total variation |", "| --- | ---: |"])
    for name, rates in sorted(
        drift["categorical"].items(), key=lambda item: -item[1]["total_variation"]
    ):
        lines.append(f"| `{name}` | {rates['total_variation']:.3f} |")

    outcomes = drift["categorical"]["poutcome"]
    category = max(
        outcomes["train_share"],
        key=lambda key: abs(outcomes["test_share"][key] - outcomes["train_share"][key]),
    )
    lines.extend(
        [
            "",
            f"Among prior-campaign outcome categories, `{category}` shifted the most, from "
            f"{outcomes['train_share'][category]:.2%} to {outcomes['test_share'][category]:.2%}. "
            "Euribor shows how economic context changed and is excluded from the models. The "
            "diagnostics measure changes in feature distributions. Concept drift would require "
            "evidence that the outcome probability given the features changed over time.",
            "",
            "![Prior campaign outcome shares and an empirical Euribor CDF](distribution-shift.png)",
        ]
    )
    if drift["numeric"]["pdays"]["train_n"] == 0:
        lines.extend(
            [
                "",
                "The fitting block had zero recorded `pdays` values. The models therefore had no "
                "training variation from which to learn an effect for days since prior contact.",
            ]
        )
    earlier, later = result["chronological_slices"]
    lines.extend(
        [
            "",
            "### Performance within the chronological holdout",
            "",
            "Two consecutive halves of the test block use the same frozen predictions and cutoffs. "
            f"Subscription prevalence was {earlier['partition']['positive_rate']:.2%} in the first "
            f"half and {later['partition']['positive_rate']:.2%} in the second. These comparisons "
            "describe how performance varied across later records. A half with only one class "
            "cannot support the ranking comparison.",
            "",
            "| Model | First-half ROC-AUC | Second-half ROC-AUC | First-half AP | Second-half AP |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in MODELS:
        first, second = earlier["models"].get(name), later["models"].get(name)
        first_auc = _number(first["roc_auc"] if first else None)
        second_auc = _number(second["roc_auc"] if second else None)
        first_ap = _number(first["average_precision"] if first else None)
        second_ap = _number(second["average_precision"] if second else None)
        lines.append(
            f"| {MODEL_LABELS[name]} | {first_auc} | {second_auc} | {first_ap} | {second_ap} |"
        )
    return "\n".join(lines)


def _report_text(result: ExperimentResult) -> str:
    dataset = result["dataset"]
    provenance = (
        "This run uses the verified UCI CSV in its original record order."
        if dataset["sha256"] == SOURCE_SHA256
        else "This run uses a local CSV with the Bank Marketing schema and assumes source order."
    )
    intro = dedent(f"""\
        # Model Reliability Lab

        How well can a model rank likely term-deposit subscribers and estimate their probabilities
        before the current phone call, when it is evaluated on later campaign records?

        ## Dataset and feature availability

        The evaluated file `{dataset["file"]}` contains {dataset["rows"]:,} rows and
        {dataset["positives"]:,} subscriptions ({dataset["positive_rate"]:.2%}). {provenance}
        The official file covers a Portuguese bank's telephone campaigns from May 2008 to November
        2010. UCI reports date order. Exact row timestamps and customer IDs are unavailable.
        [UCI Bank Marketing and CC BY 4.0 attribution]({dataset["source"]}) ·
        [Dataset DOI](https://doi.org/10.24432/C5K306) ·
        [Study](https://doi.org/10.1016/j.dss.2014.03.001).

        - **Customer records.** Eligibility for `age`, `job`, `marital`, `education`, `default`,
          `housing` and `loan` assumes a pre-call snapshot.
        - **Prior campaign.** Eligibility for `pdays`, `previous` and `poutcome` assumes the
          history was finalized before scoring.
        - **Excluded call details.** `contact`, `month` and `day_of_week` describe the recorded
          contact. `campaign` counts the current contact, too.
        - **Excluded economic context.** `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`,
          `euribor3m` and `nr.employed` lack point-in-time release and revision data.
        - **Leakage comparison.** `duration` measures the length of the current call.

        The pipeline keeps `unknown` as a category, ignores unseen categories at inference, and
        encodes `pdays = 999` with an indicator and training-median imputation of the numeric days.
        A zero placeholder keeps the numeric column defined when training has no recorded days.

        ## Experimental design

        Each protocol allocates 55% / 15% / 10% / 20% to fitting, calibration, validation and final
        testing. Chronological blocks follow CSV order. The secondary protocol uses a seeded
        permutation of the same records. Across protocols, rows can have different roles.
        Each protocol makes its model and threshold choices independently.

        Each pipeline fits preprocessing and candidate models on training rows. The trainable
        models each have two predeclared settings. Raw validation AP selects a fixed fit per
        algorithm, with the more regularized or smaller candidate first on ties. Sigmoids for
        those fits use only calibration rows. Raw and calibrated cutoffs maximize positive-class F1
        on validation, with ties going to the higher cutoff. A score at or above the cutoff counts
        as positive. F1 reflects a study operating point. A campaign decision would require costs or
        a contact budget. Models and cutoffs are frozen before scoring their protocol's test rows.

        | Chronological partition | Source positions (inclusive, from 0) | Rows | Subscriptions |
        | --- | --- | ---: | ---: |
        """)
    partitions = result["chronological"]["partitions"]
    partition_rows = "\n".join(
        f"| {name.capitalize()} | {info['first_source_row']:,} to {info['last_source_row']:,} | "
        f"{info['rows']:,} | {info['positives']:,} ({info['positive_rate']:.2%}) |"
        for name, info in partitions.items()
    )
    environment = " · ".join(f"{name} {value}" for name, value in result["environment"].items())
    limitations = dedent(f"""\
        ## Limitations and reproducibility

        - A single historical bank and a single later holdout limit generalization. Position
          ranges cannot establish time gaps or purge overlapping campaigns or customers.
        - Calls to the same client and adjacent campaign records may be dependent. Row-level
          bootstrap intervals may be too narrow and omit uncertainty from fitting and selection.
        - The pre-contact feature policy assumes point-in-time customer records. Verify feature
          availability and data collection practices before applying this design elsewhere.
        - Calibration is learned in one earlier block. Changes in case mix or subscription rate
          can change how well a recalibration transfers. Bins with few cases are noisy.

        **Run configuration.** Seed `{result["configuration"]["seed"]}`. The full configuration,
        selected parameters, split fingerprints, calibration bins and scores are in `metrics.json`.

        **CSV SHA-256.** `{dataset["sha256"]}`

        **Environment.** {environment}
        """)
    return (
        "\n\n".join(
            (
                intro.rstrip() + "\n" + partition_rows,
                _performance(result),
                _calibration(result),
                _uncertainty(result),
                _shift(result),
                limitations.rstrip(),
            )
        )
        + "\n"
    )


def render_report(metrics_path: Path, output: Path) -> Path:
    raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected metrics schema version {SCHEMA_VERSION}")
    result = cast(ExperimentResult, raw)
    text = _report_text(result)
    output.mkdir(parents=True, exist_ok=True)
    render_figures(result, output)
    path = output / "report.md"
    path.write_text(text, encoding="utf-8")
    return path
