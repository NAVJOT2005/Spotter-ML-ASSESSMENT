"""End-to-end training, cross-validation and prediction.

Run with:  python -m src.train_and_predict
Writes validation_predictions.csv and december-predictions.csv, and prints the
CV tables that feed the report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data_cleaning import (
    DECEMBER_PATH,
    PROJECT_ROOT,
    TRAIN_PATH,
    VALIDATION_PATH,
    add_target,
    city_coordinates,
    clean_frame,
    daily_market_index,
    equipment_weight_medians,
    load_december,
    load_frames,
)
from .features import STAGE2_COLUMNS, build_features, stage2_matrix
from .models import HybridModel, naive_baseline_rpm, standalone_lgbm, target_is_clean
from .validation import (
    format_metrics,
    regression_metrics,
    spatial_folds,
    temporal_folds,
)

RPM_PREDICTION_BOUNDS = (0.3, 6.0)


def prepare_training_data() -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, float], pd.Series, pd.DataFrame
]:
    train_raw, validation_raw = load_frames()
    market = daily_market_index([train_raw, validation_raw])
    medians = equipment_weight_medians(train_raw)
    train = add_target(clean_frame(train_raw, medians, market))
    validation = clean_frame(validation_raw, medians, market)
    city_table = city_coordinates(train)
    train = build_features(train)
    validation = build_features(validation)
    return train, validation, medians, market, city_table


def _rate(rpm: pd.Series, distance: pd.Series) -> pd.Series:
    return rpm.to_numpy() * distance.to_numpy()


def run_cv(train: pd.DataFrame, city_table: pd.DataFrame) -> pd.DataFrame:
    """Score the ablations on both validation axes."""
    rows: list[dict[str, object]] = []
    baseline_rpm = naive_baseline_rpm(train)

    for axis, folds in (
        ("temporal", temporal_folds(train)),
        ("spatial", spatial_folds(train)),
    ):
        for name, train_mask, validation_mask in folds:
            fit = train.loc[train_mask].reset_index(drop=True)
            hold = train.loc[validation_mask].reset_index(drop=True)
            clean = target_is_clean(hold["rpm"])
            actual_clean = _rate(hold.loc[clean, "rpm"], hold.loc[clean, "distance"])

            rows.append(
                {
                    "axis": axis,
                    "fold": name,
                    "model": "baseline_median_rpm",
                    "n": int(clean.sum()),
                    **regression_metrics(
                        actual_clean,
                        _rate(
                            pd.Series(baseline_rpm, index=hold.index)[clean],
                            hold.loc[clean, "distance"],
                        ),
                    ),
                }
            )

            # Standalone tree on raw features, including the quote_signal trap.
            standalone_features = list(
                dict.fromkeys(
                    [column for column in STAGE2_COLUMNS if "idw" not in column]
                    + ["days_since_start", "market_daily", "quote_signal"]
                )
            )
            model = standalone_lgbm()
            fit_clean = target_is_clean(fit["rpm"])
            raw_matrix = fit.loc[fit_clean, standalone_features].copy()
            raw_matrix["equipment"] = pd.Categorical(
                fit.loc[fit_clean, "equipment"],
                categories=["Dry Van", "Reefer", "Flatbed"],
            )
            model.fit(
                raw_matrix,
                fit.loc[fit_clean, "rpm"].to_numpy(),
                categorical_feature=["equipment"],
            )
            hold_matrix = hold[standalone_features].copy()
            hold_matrix["equipment"] = pd.Categorical(
                hold["equipment"], categories=["Dry Van", "Reefer", "Flatbed"]
            )
            predicted = pd.Series(
                np.clip(model.predict(hold_matrix), *RPM_PREDICTION_BOUNDS),
                index=hold.index,
            )
            rows.append(
                {
                    "axis": axis,
                    "fold": name,
                    "model": "standalone_lgbm_raw",
                    "n": int(clean.sum()),
                    **regression_metrics(
                        actual_clean, _rate(predicted[clean], hold.loc[clean, "distance"])
                    ),
                }
            )

            hybrid = HybridModel().fit(fit, fit["rpm"], city_table)
            hybrid_rpm = pd.Series(
                np.clip(hybrid.predict_rpm(hold), *RPM_PREDICTION_BOUNDS),
                index=hold.index,
            )
            rows.append(
                {
                    "axis": axis,
                    "fold": name,
                    "model": "hybrid_huber_lgbm",
                    "n": int(clean.sum()),
                    **regression_metrics(
                        actual_clean, _rate(hybrid_rpm[clean], hold.loc[clean, "distance"])
                    ),
                }
            )

            # Robustness view: unfiltered holdout, including corrupted targets.
            rows.append(
                {
                    "axis": axis,
                    "fold": name,
                    "model": "hybrid_huber_lgbm_unfiltered",
                    "n": int(len(hold)),
                    **regression_metrics(
                        _rate(hold["rpm"], hold["distance"]),
                        _rate(hybrid_rpm, hold["distance"]),
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_december_frame(
    medians: dict[str, float],
    market: pd.Series,
    city_table: pd.DataFrame,
) -> pd.DataFrame:
    december = load_december(DECEMBER_PATH)
    december["pickup_lat"] = december["pickup"].map(city_table["lat"])
    december["pickup_lon"] = december["pickup"].map(city_table["lon"])
    december["delivery_lat"] = december["delivery"].map(city_table["lat"])
    december["delivery_lon"] = december["delivery"].map(city_table["lon"])
    if december[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any().any():
        raise ValueError("December city coordinates could not be mapped")
    return clean_frame(december, medians, market)


def predict_rates(model: HybridModel, frame: pd.DataFrame) -> pd.Series:
    rpm = np.clip(model.predict_rpm(frame), *RPM_PREDICTION_BOUNDS)
    return pd.Series(rpm * frame["distance"].to_numpy(), index=frame.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the hybrid model and write predictions.")
    parser.add_argument("--skip-cv", action="store_true", help="skip cross-validation tables")
    args = parser.parse_args()

    train, validation, medians, market, city_table = prepare_training_data()
    print(f"train rows={len(train)} validation rows={len(validation)} cities={len(city_table)}")

    if not args.skip_cv:
        results = run_cv(train, city_table)
        results.to_csv(PROJECT_ROOT / "cv_results.csv", index=False)
        summary = (
            results.groupby(["axis", "model"])[["mae", "rmse", "mape_pct", "wape_pct"]]
            .mean()
            .round(3)
        )
        print("\nCV summary (mean over folds):")
        print(summary.to_string())
        print("\nPer-fold detail:")
        for _, row in results.iterrows():
            print(
                f"{row['axis']:<9} {row['fold']:<38} {row['model']:<32} "
                f"n={row['n']:<6} MAE ${row['mae']:.2f} RMSE ${row['rmse']:.2f}"
            )

    model = HybridModel().fit(train, train["rpm"], city_table)

    validation_predictions = predict_rates(model, validation)
    submission = pd.DataFrame(
        {"load_id": validation["load_id"], "predicted_rate": validation_predictions.round(2)}
    )
    submission.to_csv(PROJECT_ROOT / "validation_predictions.csv", index=False)
    print("\nValidation predictions written (the validation table has no target):")
    print(
        f"rows={len(submission)} mean ${validation_predictions.mean():.2f} "
        f"min ${validation_predictions.min():.2f} "
        f"max ${validation_predictions.max():.2f} "
        f"nan={int(validation_predictions.isna().sum())}"
    )

    december = build_december_frame(medians, market, city_table)
    december["predicted_rate"] = predict_rates(model, december).round(2)
    december_output = december[
        ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    ]
    december_output.to_csv(PROJECT_ROOT / "december-predictions.csv", index=False)

    print("\nDecember predictions (Lexington -> Fort Wayne):")
    print(
        december_output.assign(date=december_output["date"].dt.strftime("%Y-%m-%d"))
        .loc[:, ["date", "predicted_rate"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
