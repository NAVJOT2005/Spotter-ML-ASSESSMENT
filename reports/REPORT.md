# Freight Rate Prediction: Data-Quality Audit, Validation and Model

## 1. Executive summary

I model rate per mile, not posted rate, and predict `rate = rpm * distance`.
The submitted model is a two-stage hybrid:

- **Stage 1** is a Huber ridge on the structural effects: time (linear and
  quadratic), inverse distance, log distance, equipment, weight,
  daily market index and the quarter-end ramp.
- **Stage 2** is a LightGBM model on the stage-1 residual. It sees geometry,
  distance interactions, cycle features, the denoised market index and an
  inverse-distance-weighted residual of the six nearest known cities.

Cross-validation over nine folds (four expanding-window time folds, five city
holdouts) gives a mean absolute error of **$34.46** on future months and
**$35.75** on unseen cities. The median-rate baseline is about $204-214.

The three findings that drove the design:

1. `quote_signal` flips sign by month and is pure noise in the validation
   window. It is dropped.
2. Negative weights are a sign-flip bug, not bad loads. `abs()` recovers a
   usable weight signal.
3. Rate per mile has about 1.4% corrupted rows ($0.33 to $14.13 per mile). They
   are excluded from training folds only.

## 2. Data-quality audit

| Finding | Evidence | Action |
| --- | --- | --- |
| `quote_signal` regime flip | corr with rate per mile: +0.45 to +0.49 in Jan, Feb, Mar, Jun, Sep; -0.43 to -0.47 in Apr, May, Jul, Oct; -0.01 in Aug. Validation: std 0.220, corr with distance 0.011, absent from the December file | Drop the feature |
| Negative weights | 292 train rows, 145 validation rows, down to -47,500 lb | `abs(weight)` |
| Missing weights | 300 train, 165 validation rows | Equipment median plus missing flag |
| Corrupted targets | 329 rows below $1.00/mi, 340 above $4.00/mi | Filter inside training folds only |
| Noisy market index | 374 train, 249 validation values missing; per-row spread about 0.025 around the daily curve | Daily median across loads |
| Cold-start cities | 64 train cities, 72 validation cities, 8 new, 736 new lanes | Continuous geometry plus IDW residual |
| Quarter-end ramp | Rate per mile climbs through Mar, Jun and Sep and drops on the first day of the next quarter | Quarter-relative calendar features plus trend in stage 1 |
| Distance floor | Minimum distance 70.0 miles | Model rate per mile with 1/distance |

![quote_signal regime](figures/quote_signal_regime.png)

![rate per mile outliers](figures/rpm_outliers.png)

![negative weights](figures/negative_weights.png)

![quarter-end ramp](figures/quarter_end_ramp.png)

![unseen cities](figures/unseen_cities.png)

## 3. Validation and split design

A random split would leak the monthly `quote_signal` pattern and hide time
extrapolation, so I use two axes.

**Axis A, expanding window in time.** Jan-Apr -> May-Jun, Jan-Jun -> Jul-Aug,
Jan-Jul -> Aug-Sep, Jan-Aug -> Sep-Oct. The last fold has a two-month horizon,
as the real holdout does, and contains one quarter-end month.

**Axis B, spatial city holdout.** Five folds over city groups. Every load that
touches a held-out city goes to the validation side. This mimics the eight
validation-only cities.

Metrics are computed in dollars on clean targets, and once more on unfiltered
targets to show outlier sensitivity.

| Axis | Model | MAE | RMSE | MAPE | WAPE |
| --- | --- | --- | --- | --- | --- |
| Temporal | Median rate per mile | 203.55 | 293.74 | 9.26% | 8.60% |
| Temporal | Standalone LightGBM, raw features | 61.34 | 99.52 | 2.68% | 2.59% |
| Temporal | Hybrid, stage 1 + stage 2 | **34.46** | **51.44** | **1.47%** | **1.46%** |
| Spatial | Median rate per mile | 213.95 | 313.64 | 9.36% | 9.03% |
| Spatial | Standalone LightGBM, raw features | 25.60 | 40.04 | 1.10% | 1.08% |
| Spatial | Hybrid, stage 1 + stage 2 | 35.75 | 52.94 | 1.54% | 1.52% |

On unfiltered holdouts the hybrid MAE rises to about $87-92 and RMSE to about
$620. The gap is entirely the corrupted target rows, which stay in the holdout
on purpose.

The standalone tree is better on random-city folds. It can read `quote_signal`,
which is informative in most training months, and it sees the same dates for
the held-out cities. It fails when the horizon moves forward, which is the
actual validation setup, so the hybrid is submitted.

## 4. Model and error analysis

Stage 1 has no tree structure, so it can extrapolate the time trend and the
quarter-end ramp into November and December. Stage 2 is trained on residuals
and never sees the raw time index or the raw month, so it cannot plateau or
treat month 12 as month 10.

Error by distance on the Sep-Oct fold:

| Distance (miles) | MAE |
| --- | --- |
| 70-250 | $8.04 |
| 250-500 | $12.80 |
| 500-1000 | $23.37 |
| 1000-2000 | $42.36 |
| 2000+ | $67.83 |

![error breakdown](figures/error_breakdown.png)

Error grows with haul length, which is expected because a fixed percentage
error scales with the total rate. Percentage error stays near 1.5% in every
bucket.

## 5. December chart

![candidate December chart](../scorer_results/candidate_december.png)

The fixed lane is Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. The
curve has two parts:

- a weekly cycle from the denoised daily market index: Friday is the peak, the
  weekend is weaker;
- a steady climb into the Q4 quarter end, from $850.78 on December 1 to
  $901.68 on December 31.

The climb comes from the quarter-relative calendar features and the trend in
stage 1, not from month 12 being treated as a special category.

## 6. Reproducibility and limitations

`python -m src.train_and_predict` rebuilds both prediction files. The random
seed is fixed. `score.py` was run and both files passed its validation.

Limitations:

- The validation table has no target, so final accuracy on November-December
  is not known here. All quoted metrics come from cross-validation.
- I did not add a CatBoost blend or a second residual learner. The comparison
  table shows where the extra variance reduction would have to come from.
- The Loom recording is the one deliverable that is not in the repository. The
  shot-by-shot script is in `reports/LOOM_SCRIPT.md`; the recording itself has
  to be captured.

## 7. Deliverables

| File | Content |
| --- | --- |
| `validation_predictions.csv` | 12,000 final predictions, `load_id,predicted_rate` |
| `december-predictions.csv` | 31 December rows, seven original columns, `predicted_rate` filled |
| `scorer_results/candidate_december.png` | Chart written by `score.py` |
| `cv_results.csv` | Per-fold metrics behind every table in this report |
| `reports/REPORT.pdf` | This report as PDF |
| `notebooks/01_eda_and_diagnostics.ipynb` | Audit numbers, figures and CV table, cell by cell |
| `reports/LOOM_SCRIPT.md` | Timed script for the 3-minute walkthrough |
| `src/` | Cleaning, features, models, validation, CLI entry point, figures |

Rebuild everything with:

```bash
python -m src.train_and_predict
python -m src.diagnostics
python score.py --predictions validation_predictions.csv --december-predictions december-predictions.csv
python reports/build_report.py
```
