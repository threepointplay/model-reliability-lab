# Model Reliability Lab

How well can a model rank likely term-deposit subscribers and estimate their probabilities
before the current phone call, when it is evaluated on later campaign records?

## Dataset and feature availability

The evaluated file `bank-additional-full.csv` contains 41,188 rows and
4,640 subscriptions (11.27%). This run uses the verified UCI CSV in its original record order.
The official file covers a Portuguese bank's telephone campaigns from May 2008 to November
2010. UCI reports date order. Exact row timestamps and customer IDs are unavailable.
[UCI Bank Marketing and CC BY 4.0 attribution](https://archive.ics.uci.edu/dataset/222/bank+marketing) ·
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
| Train | 0 to 22,652 | 22,653 | 1,063 (4.69%) |
| Calibration | 22,653 to 28,830 | 6,178 | 543 (8.79%) |
| Validation | 28,831 to 32,949 | 4,119 | 494 (11.99%) |
| Test | 32,950 to 41,187 | 8,238 | 2,540 (30.83%) |

## Chronological holdout

The last 8,238 rows contained 2,540 subscriptions (30.83%). Logistic regression had the highest pre-contact average precision at **0.477**, compared with **0.308** for the dummy model.

| Model | ROC-AUC | AP | Precision | Recall | F1 | Log loss | Brier | Cutoff | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (train prior) | 0.500 | 0.308 | 0.308 | 1.000 | 0.471 | 0.976 | 0.282 | 0.046925 | 0 / 5,698 / 0 / 2,540 |
| Logistic regression | 0.626 | 0.477 | 0.318 | 0.895 | 0.470 | 0.822 | 0.258 | 0.045039 | 831 / 4,867 / 266 / 2,274 |
| Histogram gradient boosting | 0.525 | 0.338 | 0.319 | 0.624 | 0.422 | 0.962 | 0.279 | 0.047316 | 2,311 / 3,387 / 954 / 1,586 |

Average precision (AP) summarizes precision across recall levels. The dummy scores every row with the training subscription rate, so its holdout AP equals holdout prevalence. A never-positive classifier can achieve high accuracy with zero recall when most customers decline. Even a useful ranking may yield low precision at a high-recall cutoff. Log loss and Brier score reward accurate probabilities, with lower values preferred. Classifications use the unrounded cutoff recorded in `metrics.json`.

![Precision-recall curves for the pre-contact models and duration comparison](precision-recall.png)

## Current-call duration and leakage

The duration pipeline adds one standardized column to logistic regression, using the same training rows, holdout rows and selected regularization. Its cutoff uses the same validation procedure. Measuring duration requires the call, which makes these scores unsuitable for pre-contact evaluation.

| Model | ROC-AUC | AP | Precision | Recall | F1 | Log loss | Brier | Cutoff | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.626 | 0.477 | 0.318 | 0.895 | 0.470 | 0.822 | 0.258 | 0.045039 | 831 / 4,867 / 266 / 2,274 |
| Logistic + duration (leakage) | 0.798 | 0.606 | 0.673 | 0.487 | 0.565 | 0.889 | 0.250 | 0.065647 | 5,098 / 600 / 1,304 / 1,236 |

Adding duration changed AP by **+0.128** and ROC-AUC by **+0.172** on the same rows.

## Chronological versus random evaluation

The seeded random holdout had 11.09% subscriptions, compared with 30.83% in the chronological holdout. Compare AP to the respective dummy baseline because AP depends on prevalence. The protocols also use different training populations and test populations, so their score differences cannot isolate the effect of time ordering.

| Model | Chronological ROC-AUC | Random ROC-AUC | Chronological AP | Random AP | Chronological F1 | Random F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (train prior) | 0.500 | 0.500 | 0.308 | 0.111 | 0.471 | 0.200 |
| Logistic regression | 0.626 | 0.700 | 0.477 | 0.335 | 0.470 | 0.351 |
| Histogram gradient boosting | 0.525 | 0.704 | 0.338 | 0.334 | 0.422 | 0.355 |

## Calibration on the chronological holdout

The sigmoid maps the frozen model's log odds to an adjusted probability. The plot uses occupied equal-width bins. Larger markers represent more cases. Points above the diagonal show underprediction of the observed rate, and points below show overprediction.

| Model | Brier raw | Brier sigmoid | Δ Brier | Log loss raw | Log loss sigmoid | Δ Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.2575 | 0.2584 | +0.0009 | 0.8225 | 0.7935 | -0.0290 |
| Histogram gradient boosting | 0.2794 | 0.2602 | -0.0192 | 0.9624 | 0.8071 | -0.1554 |

![Reliability plots for both trainable models](calibration.png)

## Paired bootstrap uncertainty

Each of 1000 draws resamples chronological holdout rows with replacement and applies the same rows to both models. The intervals are 95% percentile intervals for the candidate-minus-reference score. Single-class draws are discarded for both ranking metrics. These are descriptive estimates conditional on the fitted models and this split, with no hypothesis tests or multiplicity adjustment.

| Comparison | Metric | Observed Δ | 95% interval | Valid draws | Skipped |
| --- | --- | ---: | --- | ---: | ---: |
| Logistic minus dummy | AP | +0.169 | [+0.151, +0.188] | 1,000 | 0 |
| Logistic minus dummy | ROC-AUC | +0.126 | [+0.111, +0.139] | 1,000 | 0 |
| Boosting minus dummy | AP | +0.030 | [+0.018, +0.042] | 1,000 | 0 |
| Boosting minus dummy | ROC-AUC | +0.025 | [+0.011, +0.039] | 1,000 | 0 |
| Boosting minus logistic | AP | -0.139 | [-0.159, -0.120] | 1,000 | 0 |
| Boosting minus logistic | ROC-AUC | -0.100 | [-0.118, -0.082] | 1,000 | 0 |
| Duration minus safe logistic | AP | +0.128 | [+0.109, +0.152] | 1,000 | 0 |
| Duration minus safe logistic | ROC-AUC | +0.172 | [+0.159, +0.185] | 1,000 | 0 |

## Distribution shift

The KS statistic is the largest absolute gap between two empirical cumulative distributions. Total variation is half the sum of absolute differences in category shares. Both range from zero for identical empirical distributions to one when the distributions are fully separated. The `pdays` comparison uses recorded days only, with coverage shown separately.

| Numeric feature | Training median | Holdout median | KS | Rows compared (train / holdout) |
| --- | ---: | ---: | ---: | ---: |
| `age` | 39.000 | 36.000 | 0.123 | 22,653 / 8,238 |
| `pdays` | Unavailable | 6.000 | Unavailable | 0 / 1,341 |
| `previous` | 0.000 | 0.000 | 0.407 | 22,653 / 8,238 |
| `euribor3m` | 4.960 | 1.046 | 1.000 | 22,653 / 8,238 |

| Categorical feature | Total variation |
| --- | ---: |
| `poutcome` | 0.407 |
| `default` | 0.217 |
| `job` | 0.177 |
| `pdays_recorded` | 0.163 |
| `marital` | 0.136 |
| `education` | 0.096 |
| `housing` | 0.069 |
| `loan` | 0.003 |

Among prior-campaign outcome categories, `nonexistent` shifted the most, from 100.00% to 59.33%. Euribor shows how economic context changed and is excluded from the models. The diagnostics measure changes in feature distributions. Concept drift would require evidence that the outcome probability given the features changed over time.

![Prior campaign outcome shares and an empirical Euribor CDF](distribution-shift.png)

The fitting block had zero recorded `pdays` values. The models therefore had no training variation from which to learn an effect for days since prior contact.

### Performance within the chronological holdout

Two consecutive halves of the test block use the same frozen predictions and cutoffs. Subscription prevalence was 15.73% in the first half and 45.93% in the second. These comparisons describe how performance varied across later records. A half with only one class cannot support the ranking comparison.

| Model | First-half ROC-AUC | Second-half ROC-AUC | First-half AP | Second-half AP |
| --- | ---: | ---: | ---: | ---: |
| Dummy (train prior) | 0.500 | 0.500 | 0.157 | 0.459 |
| Logistic regression | 0.521 | 0.621 | 0.199 | 0.596 |
| Histogram gradient boosting | 0.516 | 0.500 | 0.169 | 0.464 |

## Limitations and reproducibility

- A single historical bank and a single later holdout limit generalization. Position
  ranges cannot establish time gaps or purge overlapping campaigns or customers.
- Calls to the same client and adjacent campaign records may be dependent. Row-level
  bootstrap intervals may be too narrow and omit uncertainty from fitting and selection.
- The pre-contact feature policy assumes point-in-time customer records. Verify feature
  availability and data collection practices before applying this design elsewhere.
- Calibration is learned in one earlier block. Changes in case mix or subscription rate
  can change how well a recalibration transfers. Bins with few cases are noisy.

**Run configuration.** Seed `42`. The full configuration,
selected parameters, split fingerprints, calibration bins and scores are in `metrics.json`.

**CSV SHA-256.** `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`

**Environment.** python 3.12.3 · platform Windows-11-10.0.26200-SP0 · model-reliability-lab 1.0.0 · numpy 2.2.6 · pandas 2.2.3 · scipy 1.15.3 · scikit-learn 1.6.1 · matplotlib 3.10.8 · threadpoolctl 3.6.0 · joblib 1.6.0
