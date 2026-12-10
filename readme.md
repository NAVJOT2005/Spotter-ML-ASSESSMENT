# Freight Rate Prediction Challenge

A hybrid rate model for spot freight loads. A parametric Huber stage carries the
time trend and the quarter-end ramp. A LightGBM stage learns the spatial
residual on top of it.

## Setup

```bash
python -m pip install -r requirements.txt
```

Python 3.10 or newer is required.

## Run

```bash
python -m src.train_and_predict      # cross-validation, both prediction files
python score.py --predictions validation_predictions.csv --december-predictions december-predictions.csv
python -m src.diagnostics            # report figures in reports/figures/
python reports/build_report.py       # reports/REPORT.pdf from reports/REPORT.md
```

`python -m src.train_and_predict --skip-cv` skips the cross-validation tables.

## Outputs

| File | Content |
| --- | --- |
| `validation_predictions.csv` | 12,000 rows, `load_id,predicted_rate` |
| `december-predictions.csv` | 31 December rows, original seven columns, `predicted_rate` filled |
| `scorer_results/candidate_december.png` | Chart made by `score.py` |
| `cv_results.csv` | Per-fold cross-validation metrics |
| `reports/figures/` | Diagnostic plots for the report |
| `reports/REPORT.pdf` | Written report |
| `notebooks/01_eda_and_diagnostics.ipynb` | Audit, figures and CV table, cell by cell |
| `reports/LOOM_SCRIPT.md` | Timed script for the walkthrough |

## Data handling

Each trap found in the data is handled in `src/data_cleaning.py` and
`src/features.py`.

- `quote_signal` is dropped. Its correlation with rate per mile is about +0.47
  from January to March, June and September, about -0.45 in April, May, July and
  October, and about -0.01 in August. In validation it has almost no relation to
  distance and the same noise level as August.
- Negative weights are repaired with `abs()`. Only true NaN weights are
  imputed, with the training median per equipment, plus a missingness flag.
- The target is rate per mile, so variance stays stable from 70-mile to
  3,400-mile loads. Rows with rate per mile outside $1.00-$4.00 are excluded
  from training folds only.
- `market_index` is replaced by the daily median across loads on that date. This
  removes per-row noise and fills missing values without lookahead.
- Distance, inverse distance and log distance are all used, so the fixed
  pickup and drop-off cost at short distances is modelled.
- Coordinates and haversine geometry carry the spatial signal, so the eight
  validation-only cities do not fall back to a global mean. An
  inverse-distance-weighted residual of the six nearest known cities gives cold
  start cities a local market level.
- Calendar features are quarter-relative (`month_in_quarter`,
  `is_quarter_end_month`, `day_of_month`, `days_to_quarter_end`). Raw month
  and annual harmonics are not used, so December is not treated as October.

## Validation design

Two axes, both in `src/validation.py`.

1. Expanding-window temporal folds: Jan-Apr -> May-Jun, Jan-Jun -> Jul-Aug,
   Jan-Jul -> Aug-Sep, Jan-Aug -> Sep-Oct. The last fold has the same
   two-month horizon as the real November-December holdout and includes one
   quarter-end month.
2. Spatial holdout: five folds over city groups. Every load that touches a
   held-out city is scored, which mirrors the eight cold-start cities.

Metrics are reported in dollars (MAE, RMSE, MAPE, WAPE).

## Results (mean over folds, clean targets)

| Axis | Model | MAE | RMSE | MAPE | WAPE |
| --- | --- | --- | --- | --- | --- |
| Temporal | Median rate per mile | 203.55 | 293.74 | 9.26% | 8.60% |
| Temporal | Standalone LightGBM (raw features) | 61.34 | 99.52 | 2.68% | 2.59% |
| Temporal | Hybrid (stage 1 + stage 2) | 34.46 | 51.44 | 1.47% | 1.46% |
| Spatial | Median rate per mile | 213.95 | 313.64 | 9.36% | 9.03% |
| Spatial | Standalone LightGBM (raw features) | 25.60 | 40.04 | 1.10% | 1.08% |
| Spatial | Hybrid (stage 1 + stage 2) | 35.75 | 52.94 | 1.54% | 1.52% |

The standalone tree wins on random-city folds because it can use
`quote_signal`, which is strong in most training months. It loses by a wide
margin when it must extrapolate in time. Validation is a future, cold-start
window, so the hybrid is the submitted model.

## Project layout

```
src/data_cleaning.py     loading, weight repair, market denoising
src/features.py          geometry, calendar, spatial residual features
src/models.py            hybrid model and the standalone ablation
src/validation.py        temporal and spatial folds, metrics
src/train_and_predict.py CLI entry point
src/diagnostics.py       report figures
reports/REPORT.md        written report (source)
reports/REPORT.pdf       written report (PDF)
reports/build_report.py  Markdown to PDF, prints with headless Chrome
reports/LOOM_SCRIPT.md   timed walkthrough script
notebooks/01_eda_and_diagnostics.ipynb
```
