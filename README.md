# Model Reliability Lab

**Good test scores don't necessarily mean reliable predictions.**

Model Reliability Lab is a reproducible machine learning evaluation project that tests how **data leakage, evaluation strategy, probability calibration, and distribution shift** affect model conclusions. Using **41,188 records** from the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing), it examines a practical question: *Can we predict term-deposit subscriptions before calling a customer, and how much confidence should we place in the results?*

**Stack:** Python 3.12 · scikit-learn · pandas · NumPy · SciPy · matplotlib · pytest · Ruff · mypy

## What the experiments revealed

| Finding | Observed result |
| --- | --- |
| **Evaluation design matters** | Logistic regression ROC-AUC: **0.700** with a random holdout vs **0.626** with a chronological holdout |
| **Unavailable information inflates performance** | Including current-call `duration` increased logistic average precision from **0.477 to 0.606** on the chronological holdout |
| **Better ranking isn't necessarily better F1** | Logistic regression: **0.477 AP**, **0.470 F1**; all-positive dummy: **0.308 AP**, **0.471 F1** |
| **Calibration involves tradeoffs** | Sigmoid calibration reduced logistic log loss from **0.8225 to 0.7935**, but raised Brier score from **0.2575 to 0.2584** |
| **The later records look different** | Subscription prevalence rose from **4.7%** in the fitting block to **30.8%** in the chronological holdout |

These are **measured findings on one historical dataset**, not claims about prospective deployment performance. Different holdout compositions, including different positive-class rates, complicate direct comparisons across split strategies.

### Precision, recall, and leakage

![Precision–recall comparison on the chronological holdout, including the deliberately leakage-prone duration experiment](reports/reference/precision-recall.png)

### Are predicted probabilities trustworthy?

![Observed subscription rates compared with raw and sigmoid-calibrated predictions](reports/reference/calibration.png)

[Explore the full evaluation report](reports/reference/report.md) · [Inspect the experiment metrics](reports/reference/metrics.json) · [View the distribution-shift figure](reports/reference/distribution-shift.png)

## Models and results

The primary experiment trains on earlier campaign records and evaluates on the **last 8,238 records**, simulating the challenge of using historical observations to predict later outcomes. The table shows chronological-holdout results using uncalibrated probabilities and validation-selected decision cutoffs.

| Model | ROC-AUC | Average precision | F1 |
| --- | ---: | ---: | ---: |
| Dummy baseline (training prior) | 0.500 | 0.308 | **0.471** |
| **Logistic regression** | **0.626** | **0.477** | 0.470 |
| Histogram gradient boosting | 0.525 | 0.338 | 0.422 |

Logistic regression improved average precision over the dummy by **0.169**, with a **paired 95% bootstrap interval of [0.151, 0.188]** from 1,000 draws. Its F1 was nevertheless marginally below the all-positive dummy's F1 at the selected threshold—an example of why a single metric can be misleading.

## How the evaluation works

1. **Leakage-aware features.** An explicit allowlist excludes the current call's duration and campaign count, along with economic indicators whose point-in-time availability could not be verified. A separate controlled experiment deliberately adds `duration` to quantify its effect.
2. **Two split strategies.** The primary experiment preserves chronological record order; the secondary experiment uses a seeded random permutation. Both allocate **55% fitting / 15% calibration / 10% validation / 20% test**.
3. **Isolated model selection and calibration.** Each learned model is evaluated with two predefined settings, selected by validation average precision. Sigmoid calibration uses a separate block and frozen model predictions. Decision thresholds are chosen on validation data before final test scoring.
4. **Uncertainty and shift.** Paired bootstrap estimates quantify uncertainty in the average-precision improvement. Descriptive Kolmogorov–Smirnov and total-variation measures compare feature distributions across earlier and later observations.

An especially pronounced feature shift appeared in recorded prior-campaign outcomes: **0%** of fitting records versus **40.7%** of holdout records. This supports a conclusion of observed distribution shift, **not** a claim that concept drift has been proven.

## Reproduce the study

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync --locked --python 3.12 --extra dev
uv run --no-sync model-lab fetch-data
uv run --no-sync model-lab run
uv run --no-sync model-lab report
```

The data command fetches the official `bank-additional-full.csv`, verifies its SHA-256 fingerprint, and caches it under `data/`. To use a locally obtained archive, supply `fetch-data --archive /path/to/bank-marketing.zip`.

The experiment writes `artifacts/metrics.json` with dataset and partition fingerprints, model settings, random seed, thresholds, and dependency versions. The report command regenerates the Markdown report and three figures directly from the saved metrics. [Reference report](reports/reference/report.md) · [Reference metrics](reports/reference/metrics.json).

## Code and verification

| Component | Responsibilities |
| --- | --- |
| Data preparation | Loading, schema validation, splitting, preprocessing |
| Modeling | Baselines, training, model selection, calibration |
| Evaluation | Metrics, paired bootstrap intervals, distribution-shift diagnostics |
| Outputs | CLI, structured metrics, figures, report generation |

Tests run offline on synthetic data and cover dataset handling, leakage exclusion, partition and calibration isolation, numerical metrics, reproducibility, and reporting. GitHub Actions is configured to run pytest, Ruff, and mypy with the locked environment.

```sh
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

The implementation agent reported **19 passing tests**, clean lint and strict typing, and **byte-identical outputs across two complete experimental runs**. GitHub-hosted CI execution should be verified after publishing.

## Dataset and limitations

The study uses historical marketing campaigns from **one Portuguese bank (May 2008–November 2010)**. The source preserves record order but does not supply exact per-record timestamps or customer identifiers. Accordingly, it cannot validate real-world deployment performance, rule out repeated customers across partitions, or provide customer-grouped evaluation. Dependence between observations may make row-bootstrap confidence intervals too narrow. Feature eligibility assumes customer details and prior-campaign history were known before the current call.

**Dataset attribution:** [Moro, Rita, and Cortez — UCI Bank Marketing (CC BY 4.0)](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing) · [DOI: 10.24432/C5K306](https://doi.org/10.24432/C5K306)
