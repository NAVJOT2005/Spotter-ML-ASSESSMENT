# Loom script: 3 minutes

Target length 2 min 50 s. One browser tab with the repository open and one
terminal. Numbers below match `reports/REPORT.md`.

## 0:00 - 0:20 | What this is

Screen: `readme.md`.

Say:

> This is my submission for the freight rate challenge. The task is to predict
> the posted rate for 12,000 loads in November and December, and one fixed lane
> for every day of December. My model predicts rate per mile, then multiplies by
> distance. The result is a mean absolute error of 34 dollars on future months.

## 0:20 - 0:55 | Three data traps

Screen: `reports/figures/quote_signal_regime.png`, then
`reports/figures/negative_weights.png`.

Say:

> I did not start with a model. I started with the data. Three traps mattered.
>
> First, `quote_signal` flips sign by month. It is plus 0.47 in the first
> quarter, minus 0.45 in April, May, July and October, and about zero in August
> and in the validation window. Any model that leans on it will read the wrong
> sign in November. I drop it.
>
> Second, 292 weights in train and 145 in validation are negative, down to
> minus 47,000 pounds. That is a sign-flip bug, not a real load. `abs()` gives a
> normal weight curve again.
>
> Third, about 1.4 percent of the target rows are corrupt: 329 loads below one
> dollar per mile, 340 above four. I drop them from the training folds only, so
> the holdout stays honest.

## 0:55 - 1:25 | Two-axis validation

Screen: `readme.md`, validation section, then the results table.

Say:

> A random split would cheat. It leaks the monthly `quote_signal` pattern and it
> hides time extrapolation. So I validate on two axes. Four expanding-window
> time folds, the last one a two-month horizon, the same as the real holdout. And
> five city holdouts, because validation brings 8 cities and 736 lanes that
> training never sees.
>
> The median-rate baseline is about 204 dollars. A standalone LightGBM gets 61
> dollars on future months but only 26 on random cities, because it can read
> `quote_signal`. My hybrid gets 34 dollars on future months and 36 on cold
> cities. It is the only model that holds on both axes.

## 1:25 - 2:00 | Model

Screen: `reports/figures/quarter_end_ramp.png`.

Say:

> The model has two stages. Stage 1 is a Huber regression on time, distance,
> weight, equipment, the daily market index and the quarter-end ramp. It carries
> the trend, so it can extrapolate into December. Stage 2 is LightGBM on the
> residual, with geometry, the weekly cycle and an inverse-distance-weighted
> residual of the six nearest known cities, so a new city gets a local market
> level instead of a global mean.
>
> This plot is why that split matters. In March, June and September the rate per
> mile climbs to the last day of the month and then snaps back. A tree that never
> sees month 12 would flatten that. The parametric stage extrapolates it.

## 2:00 - 2:25 | December output

Screen: `scorer_results/candidate_december.png`.

Say:

> The December lane is Lexington to Fort Wayne, 360 miles, dry van, 32,000
> pounds. The curve shows the weekly cycle from the denoised market index, plus a
> steady climb into the fourth-quarter end, from 851 dollars on December 1st to
> 902 dollars on December 31st. Both files pass `score.py`.

## 2:25 - 2:50 | Limits

Screen: `reports/REPORT.pdf`, limitations section.

Say:

> Two limits. The validation table has no target, so every number I quote comes
> from cross-validation, not from the real holdout. And I did not add a CatBoost
> blend or a second residual learner. The comparison table shows where that extra
> variance reduction would have to come from. The repository rebuilds both
> prediction files with one command.

## Checklist before recording

- Run `python -m src.train_and_predict` so `cv_results.csv` is current.
- Run `python -m src.diagnostics` so the figures are current.
- Run `python score.py --predictions validation_predictions.csv --december-predictions december-predictions.csv`.
- Open the four figures and the README in tabs, in the order above.
- Set the Loom to 1080p, camera off, and speak at about 140 words per minute.
