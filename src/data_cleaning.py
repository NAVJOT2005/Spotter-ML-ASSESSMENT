"""Loading and cleaning of the freight load tables.

Every cleaning step is deterministic and fit on training data only.
The validation table is never used to fit weights or market statistics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "train-test.csv"
VALIDATION_PATH = PROJECT_ROOT / "validation.csv"
DECEMBER_PATH = PROJECT_ROOT / "december-chart-inputs.csv"

DATE_COLUMN = "date"
REQUIRED_COLUMNS = (
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
)


def load_frames(
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_path, parse_dates=[DATE_COLUMN])
    validation = pd.read_csv(validation_path, parse_dates=[DATE_COLUMN])
    return train, validation


def load_december(path: Path = DECEMBER_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=[DATE_COLUMN])
    return frame


def daily_market_index(frames: list[pd.DataFrame]) -> pd.Series:
    """Median market_index per calendar date, across all rows given.

    The per-row value carries noise. The daily median is the same national
    curve with far less jitter, and it also fills missing per-row values.
    """
    parts = [
        frame.loc[frame["market_index"].notna(), [DATE_COLUMN, "market_index"]]
        for frame in frames
        if "market_index" in frame.columns
    ]
    stacked = pd.concat(parts, ignore_index=True)
    return stacked.groupby(DATE_COLUMN)["market_index"].median().sort_index()


def equipment_weight_medians(frame: pd.DataFrame) -> dict[str, float]:
    """Median true weight per equipment, after the sign-flip repair."""
    weights = frame["weight"].abs()
    medians = weights.groupby(frame["equipment"]).median()
    return {str(k): float(v) for k, v in medians.items()}


def clean_weights(
    frame: pd.DataFrame, equipment_medians: dict[str, float]
) -> tuple[pd.Series, pd.Series]:
    """Repair negative weights with abs() and impute only true NaN weights."""
    weights = frame["weight"].abs()
    missing = frame["weight"].isna()
    fallback = float(np.median(list(equipment_medians.values())))
    filled = weights.fillna(frame["equipment"].map(equipment_medians)).fillna(fallback)
    return filled.astype(float), missing.astype(float)


def add_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the per-mile target, rpm."""
    result = frame.copy()
    result["rpm"] = result["posted_rate"] / result["distance"]
    return result


def clean_frame(
    frame: pd.DataFrame,
    equipment_medians: dict[str, float],
    market: pd.Series,
) -> pd.DataFrame:
    """Apply all row-level cleaning to a train, validation or December table."""
    result = frame.copy()
    result[DATE_COLUMN] = pd.to_datetime(result[DATE_COLUMN])
    weight, weight_missing = clean_weights(result, equipment_medians)
    result["weight_clean"] = weight
    result["weight_is_missing"] = weight_missing
    result["market_daily"] = result[DATE_COLUMN].map(market)
    if "market_index" in result.columns:
        result["market_index_missing"] = result["market_index"].isna().astype(float)
    else:
        result["market_index_missing"] = 0.0
    # A date can be absent from the market series; use the overall median then.
    if result["market_daily"].isna().any():
        result["market_daily"] = result["market_daily"].fillna(float(market.median()))
    return result


def city_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    """City table with fixed coordinates from the training data."""
    pickups = frame[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    dropoffs = frame[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    table = pd.concat([pickups, dropoffs], ignore_index=True)
    return table.groupby("city")[["lat", "lon"]].median()
