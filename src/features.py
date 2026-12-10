"""Feature engineering for the hybrid freight rate model.

Features are split into a structural block (used by the parametric stage)
and a nonlinear block (used by the gradient boosted residual stage).
quote_signal is never used: it flips sign by month and is pure noise in the
November-December validation window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START_DATE = pd.Timestamp("2025-01-01")
EQUIPMENTS = ("Dry Van", "Reefer", "Flatbed")
EARTH_RADIUS_MILES = 3958.8

STAGE1_COLUMNS = [
    "days_since_start",
    "days_since_start_sq",
    "inv_distance",
    "log_distance",
    "weight_k",
    "weight_is_missing",
    "market_daily",
    "quarter_end_ramp",
    "dow_sin",
    "dow_cos",
    "equip_reefer",
    "equip_flatbed",
]

STAGE2_COLUMNS = [
    "distance",
    "inv_distance",
    "log_distance",
    "sqrt_distance",
    "weight_k",
    "weight_is_missing",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    "haversine_miles",
    "circuity_ratio",
    "bearing_sin",
    "bearing_cos",
    "month_in_quarter",
    "is_quarter_end_month",
    "day_of_month",
    "quarter_end_ramp",
    "days_to_quarter_end",
    "dow",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "market_daily",
    "pickup_idw_residual",
    "delivery_idw_residual",
]


def haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing_degrees(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2_r - lon1_r
    y = np.sin(dlon) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    return np.degrees(np.arctan2(y, x))


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Calendar features that generalise past October.

    Raw month and a raw annual harmonic are deliberately not used: the trees
    would treat month 12 as month 10. Quarter-relative terms carry the
    quarter-end ramp that repeats in December.
    """
    result = frame.copy()
    dates = pd.to_datetime(result["date"])
    result["days_since_start"] = (dates - START_DATE).dt.days.astype(float)
    result["days_since_start_sq"] = (result["days_since_start"] / 100.0) ** 2
    result["month"] = dates.dt.month
    result["month_in_quarter"] = ((dates.dt.month - 1) % 3 + 1).astype(float)
    result["is_quarter_end_month"] = dates.dt.month.isin([3, 6, 9, 12]).astype(float)
    result["day_of_month"] = dates.dt.day.astype(float)
    result["quarter_end_ramp"] = result["is_quarter_end_month"] * result["day_of_month"]
    # Days until the next quarter boundary, 0 on the last day of a quarter.
    quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    result["days_to_quarter_end"] = (quarter_end - dates).dt.days.astype(float)
    result["dow"] = dates.dt.dayofweek.astype(float)
    angle = 2 * np.pi * result["dow"] / 7.0
    result["dow_sin"] = np.sin(angle)
    result["dow_cos"] = np.cos(angle)
    result["is_weekend"] = (result["dow"] >= 5).astype(float)
    return result


def add_geometry_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    distance = result["distance"].astype(float)
    result["inv_distance"] = 1.0 / distance
    result["log_distance"] = np.log(distance)
    result["sqrt_distance"] = np.sqrt(distance)
    result["weight_k"] = result["weight_clean"] / 1000.0

    pickup_lat = result["pickup_lat"].astype(float)
    pickup_lon = result["pickup_lon"].astype(float)
    delivery_lat = result["delivery_lat"].astype(float)
    delivery_lon = result["delivery_lon"].astype(float)
    result["delta_lat"] = delivery_lat - pickup_lat
    result["delta_lon"] = delivery_lon - pickup_lon
    straight = haversine_miles(pickup_lat, pickup_lon, delivery_lat, delivery_lon)
    result["haversine_miles"] = straight
    result["circuity_ratio"] = distance / np.maximum(straight, 1.0)
    bearing = np.radians(
        bearing_degrees(pickup_lat, pickup_lon, delivery_lat, delivery_lon)
    )
    result["bearing_sin"] = np.sin(bearing)
    result["bearing_cos"] = np.cos(bearing)

    for equipment in EQUIPMENTS:
        column = "equip_" + equipment.lower().replace(" ", "_")
        result[column] = (result["equipment"] == equipment).astype(float)
    return result


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add every engineered column. Residual city columns are added later."""
    result = add_geometry_features(frame)
    result = add_calendar_features(result)
    if "market_daily" not in result.columns:
        result["market_daily"] = np.nan
    result["market_daily"] = result["market_daily"].astype(float)
    return result


def spatial_residual_features(
    apply_frame: pd.DataFrame,
    city_table: pd.DataFrame,
    pickup_values: pd.Series,
    delivery_values: pd.Series,
    pickup_exclude: pd.Series | None = None,
    delivery_exclude: pd.Series | None = None,
    k: int = 6,
    power: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """Inverse-distance-weighted residual of the k nearest known cities.

    Unknown cities inherit a smooth local market surface instead of a
    global-mean fallback. When fitting the residual stage, the row's own city
    is excluded as a neighbour so its residual does not leak into its feature.
    """
    cities = city_table.index.to_numpy()
    city_lat = city_table["lat"].to_numpy(dtype=float)
    city_lon = city_table["lon"].to_numpy(dtype=float)
    pickup_lookup = pickup_values.reindex(cities).to_numpy(dtype=float)
    delivery_lookup = delivery_values.reindex(cities).to_numpy(dtype=float)
    city_position = {str(city): i for i, city in enumerate(cities)}

    def lookup(
        lat: np.ndarray,
        lon: np.ndarray,
        values: np.ndarray,
        exclude: pd.Series | None,
    ) -> np.ndarray:
        distance = haversine_miles(
            lat[:, None], lon[:, None], city_lat[None, :], city_lon[None, :]
        )
        distance = np.maximum(distance, 1.0)
        if exclude is not None:
            own = np.array(
                [city_position.get(str(city), -1) for city in exclude], dtype=int
            )
            rows_with_own = np.flatnonzero(own >= 0)
            if rows_with_own.size:
                distance[rows_with_own, own[rows_with_own]] = np.inf
        nearest = np.argsort(distance, axis=1)[:, :k]
        rows = np.arange(distance.shape[0])[:, None]
        weights = 1.0 / distance[rows, nearest] ** power
        weights = np.where(np.isfinite(weights), weights, 0.0)
        picked = values[nearest]
        valid = ~np.isnan(picked)
        weights = weights * valid
        numerator = np.nansum(weights * np.nan_to_num(picked), axis=1)
        denominator = weights.sum(axis=1)
        result = np.divide(
            numerator, denominator, out=np.full(len(lat), np.nan), where=denominator > 0
        )
        return result

    pickup_lat = apply_frame["pickup_lat"].to_numpy(dtype=float)
    pickup_lon = apply_frame["pickup_lon"].to_numpy(dtype=float)
    delivery_lat = apply_frame["delivery_lat"].to_numpy(dtype=float)
    delivery_lon = apply_frame["delivery_lon"].to_numpy(dtype=float)
    pickup_feature = lookup(pickup_lat, pickup_lon, pickup_lookup, pickup_exclude)
    delivery_feature = lookup(
        delivery_lat, delivery_lon, delivery_lookup, delivery_exclude
    )
    return pd.Series(pickup_feature), pd.Series(delivery_feature)


def stage1_matrix(
    frame: pd.DataFrame, columns: tuple[str, ...] | list[str] = STAGE1_COLUMNS
) -> pd.DataFrame:
    return frame[list(columns)].astype(float)


def stage2_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    matrix = frame[STAGE2_COLUMNS].copy()
    matrix["equipment"] = pd.Categorical(
        frame["equipment"], categories=list(EQUIPMENTS)
    )
    return matrix
