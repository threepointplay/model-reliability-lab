# Model Reliability Lab

How trustworthy are term-deposit subscription predictions **before the current phone call**, when models trained on early records are evaluated on later ones? This project uses 41,188 ordered records from UCI Bank Marketing to measure ranking, probability quality, and the effect of evaluation design.

## Results on the chronological holdout

The last 8,238 records had a **30.8% subscription rate**, up from **4.7%** in the fitting block. Scores below use raw probabilities and cutoffs selected on validation.

| Model | ROC-AUC | Average precision | F1 |
| --- | ---: | ---: | ---: |
| Dummy (training prior) | 0.500 | 0.308 | 0.471 |
| Logistic regression | **0.626** | **0.477** | 0.470 |
| Histogram gradient boosting | 0.525 | 0.338 | 0.422 |

- **Ranking and operating point.** Logistic regression gained **0.169 average precision** over the dummy (paired 95% interval **[0.151, 0.188]**). At its validation-selected cutoff, it scored 0.470 F1. The all-positive dummy scored 0.471.
- **Leakage.** Adding current-call `duration` lifted logistic average precision to **0.606** (+0.128) on the same holdout. That measurement uses information observed during the call.
- **Split sensitivity.** Logistic ROC-AUC was **0.700 on the random split** and **0.626 on the chronological split**. The random holdout had 11.1% positives, so each split’s dummy AP provides a different reference.
- **Calibration.** The sigmoid lowered logistic log loss from **0.8225 to 0.7935** while Brier score rose from **0.2575 to 0.2584**. Boosting improved on both probability scores.
- **Distribution shift.** Recorded prior-campaign outcomes appeared in **0% of fitting rows** and **40.7% of holdout rows**. This documents a feature-distribution change. Concept drift would require evidence of a change in outcomes conditional on features.

![Precision-recall curves on the chronological holdout, with a dashed curve for the duration leakage comparison](reports/reference/precision-recall.png)

![Raw and sigmoid-calibrated probabilities against observed subscription rates](reports/reference/calibration.png)

[Full study report](reports/reference/report.md) · [Structured metrics](reports/reference/metrics.json) · [Distribution-shift figure](reports/reference/distribution-shift.png)

## Evaluation design

1. **Preserve source order.** The primary protocol uses consecutive fitting, calibration, validation, and test blocks (55% / 15% / 10% / 20%). The secondary protocol applies a seeded permutation and the same proportions.
2. **Audit features before fitting.** An explicit allowlist keeps customer data and prior-campaign history. Current-call fields, the campaign count that includes the current call, and economic indicators without verifiable point-in-time releases are excluded. Only the controlled leakage comparison adds `duration`.
3. **Freeze models and thresholds.** Each learned model has two predeclared settings, fitted with its preprocessing on the fitting block. Validation AP selects a setting. A dedicated calibration block fits a sigmoid on frozen predictions, and validation F1 selects cutoffs before either version is scored on test.
4. **Measure uncertainty and shift.** The chronological test uses paired percentile bootstrap intervals with 1,000 draws and descriptive KS and total-variation distances between fitting and test features.

## Reproduce the study

Run these commands from the repository root with Python 3.12 and `uv` available.

```sh
uv sync --locked --python 3.12 --extra dev
uv run --no-sync model-lab fetch-data
uv run --no-sync model-lab run
uv run --no-sync model-lab report
```

`fetch-data` extracts the official `bank-additional-full.csv` and verifies its SHA-256 before caching it under `data/`. For a local copy of the official outer ZIP, pass `--archive /path/to/bank-marketing.zip`. The run writes `artifacts/metrics.json`, recording the dataset fingerprint, partition fingerprints, seed, model settings, thresholds, and dependency versions. The report command regenerates the Markdown and three PNGs from that JSON alone.

## Code and checks

| Area | Modules |
| --- | --- |
| Data and experiment setup | `data`, `splitting`, `preprocessing`, `models` |
| Evaluation and analysis | `metrics`, `calibration`, `bootstrap`, `drift`, `experiment` |
| Entry point and outputs | `cli`, `reporting`, `figures` |

GitHub Actions runs Ruff, mypy, and pytest against the locked environment. Tests use synthetic records and cover caching, schema checks, leakage exclusion, split and calibration isolation, metrics, reproducibility, and report generation.

```sh
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv run --no-sync pytest
```

## Data and limitations

UCI documents a Portuguese bank’s campaigns from May 2008 through November 2010. The CSV exposes row order but no exact timestamps or customer IDs. This limits the study to one historical holdout and prevents identifying repeated customers for grouped evaluation. Dependence between calls can make the row bootstrap intervals too narrow. Feature eligibility assumes customer and prior-campaign records are available before scoring. [Moro, Rita, and Cortez, UCI Bank Marketing dataset (CC BY 4.0)](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing) · [Dataset DOI](https://doi.org/10.24432/C5K306).
