"""Validation design: expanding-window temporal CV and spatial city holdout.

Temporal folds mirror the production shift: predict two future months after
seeing only past months. Spatial folds mirror the eight cold-start cities in
the validation table.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def temporal_folds(
    frame: pd.DataFrame,
    fold_specs: tuple[tuple[int, int, int, int], ...] = (
        (1, 4, 5, 6),
        (1, 6, 7, 8),
        (1, 7, 8, 9),
        (1, 8, 9, 10),
    ),
) -> Iterator[tuple[str, pd.Series, pd.Series]]:
    """Yield (name, train_mask, validation_mask) for expanding-window folds."""
    months = frame["date"].dt.month
    for first, last, val_first, val_last in fold_specs:
        train_mask = months.between(first, last)
        validation_mask = months.between(val_first, val_last)
        name = f"train_M{first}-M{last}__test_M{val_first}-M{val_last}"
        yield name, train_mask, validation_mask


def spatial_folds(
    frame: pd.DataFrame, n_splits: int = 5, seed: int = 7
) -> Iterator[tuple[str, pd.Series, pd.Series]]:
    """Hold out city groups so every load touching a held-out city is scored."""
    cities = np.array(
        sorted(set(frame["pickup"]) | set(frame["delivery"])), dtype=object
    )
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(cities)
    for index, chunk in enumerate(np.array_split(shuffled, n_splits)):
        held_out = set(chunk)
        validation_mask = frame["pickup"].isin(held_out) | frame["delivery"].isin(
            held_out
        )
        yield f"spatial_fold_{index}", ~validation_mask, validation_mask


def regression_metrics(
    actual_rate: pd.Series, predicted_rate: pd.Series
) -> dict[str, float]:
    actual = np.asarray(actual_rate, dtype=float)
    predicted = np.asarray(predicted_rate, dtype=float)
    error = predicted - actual
    absolute = np.abs(error)
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(np.mean(absolute / np.maximum(actual, 1.0)) * 100),
        "wape_pct": float(absolute.sum() / max(actual.sum(), 1.0) * 100),
        "bias": float(error.mean()),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"MAE ${metrics['mae']:.2f} | RMSE ${metrics['rmse']:.2f} | "
        f"MAPE {metrics['mape_pct']:.2f}% | WAPE {metrics['wape_pct']:.2f}% | "
        f"bias ${metrics['bias']:+.2f}"
    )
