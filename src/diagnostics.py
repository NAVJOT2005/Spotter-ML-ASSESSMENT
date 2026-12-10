"""Diagnostics that prove each data-quality trap, plus error breakdown.

Run with:  python -m src.diagnostics
Writes figures into reports/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_cleaning import PROJECT_ROOT, city_coordinates
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import STAGE1_COLUMNS, build_features, stage1_matrix
from .models import HybridModel, target_is_clean
from .train_and_predict import prepare_training_data
from .validation import temporal_folds

FIGURES = PROJECT_ROOT / "reports" / "figures"
COLOR = "#064A56"
ACCENT = "#C2611B"


def _style(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9DAFB3")


def quote_signal_plot(train: pd.DataFrame, validation: pd.DataFrame) -> Path:
    train = train.assign(rpm=train["posted_rate"] / train["distance"])
    monthly = (
        train.groupby(train["date"].dt.strftime("%Y-%m"))
        .apply(
            lambda group: group["quote_signal"].corr(group["rpm"]), include_groups=False
        )
        .rename("train")
    )
    validation_corr = validation["quote_signal"].corr(
        validation["distance"]
    )
    labels = list(monthly.index) + ["Nov-Dec\n(validation)"]
    values = list(monthly.values) + [validation_corr]
    colors = [COLOR if value >= 0 else ACCENT for value in values]
    colors[-1] = "#8A9BA0"

    figure, axis = plt.subplots(figsize=(9.5, 4.0), dpi=170)
    axis.bar(labels, values, color=colors, width=0.62)
    axis.axhline(0, color="#455A60", linewidth=1)
    axis.set_ylim(-0.6, 0.6)
    axis.set_ylabel("corr(quote_signal, rate per mile)")
    axis.set_title(
        "quote_signal flips sign by month and is noise in validation",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axis.tick_params(axis="x", rotation=35)
    _style(axis)
    figure.tight_layout()
    path = FIGURES / "quote_signal_regime.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def target_outlier_plot(train: pd.DataFrame) -> Path:
    rpm = train["posted_rate"] / train["distance"]
    low = int((rpm < 1.0).sum())
    high = int((rpm > 4.0).sum())
    figure, axis = plt.subplots(figsize=(9.5, 4.0), dpi=170)
    axis.hist(rpm.clip(0, 5), bins=120, color=COLOR, alpha=0.9)
    axis.axvspan(0, 1.0, color=ACCENT, alpha=0.25)
    axis.axvspan(4.0, 5.0, color=ACCENT, alpha=0.25)
    axis.set_xlabel("Rate per mile ($/mile), clipped at $5")
    axis.set_ylabel("Loads")
    axis.set_title(
        f"Target corruptions: {low} rows below $1.00/mi, {high} rows above $4.00/mi",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    _style(axis)
    figure.tight_layout()
    path = FIGURES / "rpm_outliers.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def negative_weight_plot(train: pd.DataFrame, validation: pd.DataFrame) -> Path:
    negative = train[train["weight"] < 0]
    positive_sample = train[train["weight"] > 0].sample(
        n=min(4000, int((train["weight"] > 0).sum())), random_state=42
    )
    figure, axis = plt.subplots(figsize=(9.5, 4.0), dpi=170)
    axis.scatter(
        positive_sample["weight"].abs() / 1000,
        positive_sample["posted_rate"] / positive_sample["distance"],
        s=6,
        color="#B9C8CB",
        label="positive weight",
    )
    axis.scatter(
        negative["weight"].abs() / 1000,
        negative["posted_rate"] / negative["distance"],
        s=9,
        color=ACCENT,
        label=f"negative weight (n={len(negative)} train, "
        f"{int((validation['weight'] < 0).sum())} validation)",
    )
    axis.set_ylim(0, 4.5)
    axis.set_xlabel("|weight| (thousand lb)")
    axis.set_ylabel("Rate per mile ($)")
    axis.set_title(
        "Negative weights behave like positive weights once abs() is applied",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axis.legend(frameon=False, loc="upper right")
    _style(axis)
    figure.tight_layout()
    path = FIGURES / "negative_weights.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def quarter_end_plot(train: pd.DataFrame) -> Path:
    """Show the ramp with a stage 1 that is not told about quarter ends."""
    features = build_features(train)
    plain_columns = [c for c in STAGE1_COLUMNS if c != "quarter_end_ramp"]
    plain = make_pipeline(
        StandardScaler(),
        HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=500),
    )
    plain.fit(stage1_matrix(features, plain_columns), train["rpm"].to_numpy())
    residual = train["rpm"] - plain.predict(stage1_matrix(features, plain_columns))
    frame = pd.DataFrame(
        {
            "date": train["date"],
            "day": train["date"].dt.day,
            "month": train["date"].dt.month,
            "residual": residual,
        }
    )
    quarter_end_months = [3, 6, 9]
    normal_months = [1, 2, 4, 5, 7, 8, 10]

    figure, axis = plt.subplots(figsize=(9.5, 4.0), dpi=170)
    for months, color, label in (
        (normal_months, "#B9C8CB", "normal months"),
        (quarter_end_months, ACCENT, "quarter-end months (Mar, Jun, Sep)"),
    ):
        subset = frame[frame["month"].isin(months)]
        curve = (
            subset.groupby("day")["residual"]
            .median()
            .rolling(5, center=True, min_periods=1)
            .mean()
        )
        axis.plot(curve.index, curve.values, color=color, linewidth=2.2, label=label)
    axis.axhline(0, color="#455A60", linewidth=0.9)
    axis.set_xlabel("Day of month")
    axis.set_ylabel("Rate per mile residual ($/mile)")
    axis.set_title(
        "Quarter-end months ramp up to the last day, then snap back",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axis.legend(frameon=False, loc="lower right")
    _style(axis)
    figure.tight_layout()
    path = FIGURES / "quarter_end_ramp.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def unseen_cities_plot(train: pd.DataFrame, validation: pd.DataFrame) -> Path:
    table = city_coordinates(train)
    seen = set(train["pickup"]) | set(train["delivery"])
    unseen = sorted((set(validation["pickup"]) | set(validation["delivery"])) - seen)
    unseen_coords = city_coordinates(validation).loc[unseen]

    figure, axis = plt.subplots(figsize=(9.5, 4.6), dpi=170)
    axis.scatter(table["lon"], table["lat"], s=22, color="#B9C8CB", label="64 training cities")
    axis.scatter(
        unseen_coords["lon"],
        unseen_coords["lat"],
        s=55,
        color=ACCENT,
        edgecolor="white",
        linewidth=0.6,
        label="8 validation-only cities",
        zorder=3,
    )
    for name, row in unseen_coords.iterrows():
        axis.annotate(
            name,
            (row["lon"], row["lat"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
            color="#455A60",
        )
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.set_title(
        "Validation adds 8 cold-start cities and 736 unseen lanes",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axis.legend(frameon=False, loc="lower left")
    _style(axis)
    figure.tight_layout()
    path = FIGURES / "unseen_cities.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def error_breakdown_plot(train: pd.DataFrame, city_table: pd.DataFrame) -> pd.DataFrame:
    name, train_mask, validation_mask = next(
        temporal_folds(train, ((1, 8, 9, 10),))
    )
    fit = train.loc[train_mask].reset_index(drop=True)
    hold = train.loc[validation_mask].reset_index(drop=True)
    model = HybridModel().fit(fit, fit["rpm"], city_table)
    hold = hold.assign(
        predicted_rpm=model.predict_rpm(hold),
        actual_rate=hold["posted_rate"],
    )
    hold["predicted_rate"] = hold["predicted_rpm"] * hold["distance"]
    hold["abs_error"] = (hold["predicted_rate"] - hold["actual_rate"]).abs()
    clean = target_is_clean(hold["rpm"])
    hold = hold.loc[clean]

    bins = [0, 250, 500, 1000, 2000, 4000]
    labels = ["70-250", "250-500", "500-1000", "1000-2000", "2000+"]
    hold["distance_bucket"] = pd.cut(hold["distance"], bins=bins, labels=labels)
    by_distance = hold.groupby("distance_bucket", observed=True)["abs_error"].mean()
    by_equipment = hold.groupby("equipment")["abs_error"].mean()

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=170)
    axes[0].bar(by_distance.index.astype(str), by_distance.values, color=COLOR, width=0.6)
    axes[0].set_title("MAE by distance (miles)", loc="left", fontsize=12, fontweight="bold")
    axes[1].bar(by_equipment.index, by_equipment.values, color=COLOR, width=0.55)
    axes[1].set_title("MAE by equipment", loc="left", fontsize=12, fontweight="bold")
    for axis in axes:
        axis.set_ylabel("Mean absolute error ($)")
        _style(axis)
    figure.tight_layout()
    figure.savefig(FIGURES / "error_breakdown.png", bbox_inches="tight")
    plt.close(figure)
    return pd.DataFrame(
        {
            "distance_bucket": by_distance.index.astype(str),
            "mae": by_distance.values,
        }
    )


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, validation, _, _, city_table = prepare_training_data()
    model = HybridModel().fit(train, train["rpm"], city_table)

    paths = [
        quote_signal_plot(train, validation),
        target_outlier_plot(train),
        negative_weight_plot(train, validation),
        quarter_end_plot(train),
        unseen_cities_plot(train, validation),
    ]
    breakdown = error_breakdown_plot(train, city_table)
    print("Figures:")
    for path in paths:
        print(f"  {path.relative_to(PROJECT_ROOT)}")
    print(f"  {(FIGURES / 'error_breakdown.png').relative_to(PROJECT_ROOT)}")
    print("\nError by distance on the Sep-Oct fold:")
    print(breakdown.to_string(index=False))


if __name__ == "__main__":
    main()
