"""Hybrid model: parametric trend stage plus a boosted residual stage.

Stage 1 is a Huber ridge fit on structural effects. It extrapolates the time
trend and the quarter-end ramp into November and December, where a tree alone
would return a flat line. Stage 2 is a LightGBM model on the stage-1 residual
with spatial and calendar features but without the raw time index.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import (
    STAGE1_COLUMNS,
    build_features,
    spatial_residual_features,
    stage1_matrix,
    stage2_matrix,
)

RPM_FLOOR = 1.0
RPM_CEILING = 4.0


def target_is_clean(rpm: pd.Series) -> pd.Series:
    return rpm.between(RPM_FLOOR, RPM_CEILING)


@dataclass
class HybridModel:
    """Fit stage 1, then stage 2 on residuals."""

    lgb_params: dict = field(
        default_factory=lambda: {
            "objective": "huber",
            "alpha": 0.15,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "min_child_samples": 40,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "n_estimators": 700,
            "verbose": -1,
            "random_state": 42,
            "n_jobs": -1,
        }
    )
    random_state: int = 42
    stage1_columns: tuple[str, ...] = field(
        default_factory=lambda: tuple(STAGE1_COLUMNS)
    )

    def __post_init__(self) -> None:
        self.stage1 = None
        self.stage2 = None
        self.city_table: pd.DataFrame | None = None
        self.pickup_city_residual: pd.Series | None = None
        self.delivery_city_residual: pd.Series | None = None

    def _fit_stage1(self, features: pd.DataFrame, rpm: pd.Series) -> None:
        model = make_pipeline(
            StandardScaler(),
            HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=500),
        )
        model.fit(stage1_matrix(features, self.stage1_columns), rpm.to_numpy())
        self.stage1 = model

    def _city_tables(
        self, features: pd.DataFrame, residuals: pd.Series
    ) -> tuple[pd.Series, pd.Series]:
        assert self.city_table is not None
        pickup = residuals.groupby(features["pickup"].to_numpy()).mean()
        delivery = residuals.groupby(features["delivery"].to_numpy()).mean()
        pickup = pickup.reindex(self.city_table.index)
        delivery = delivery.reindex(self.city_table.index)
        self.pickup_city_residual = pickup
        self.delivery_city_residual = delivery
        return pickup, delivery

    def _add_spatial_features(
        self, features: pd.DataFrame, exclude_own_city: bool
    ) -> pd.DataFrame:
        assert self.city_table is not None
        assert self.pickup_city_residual is not None
        assert self.delivery_city_residual is not None
        pickup_feature, delivery_feature = spatial_residual_features(
            features,
            self.city_table,
            self.pickup_city_residual,
            self.delivery_city_residual,
            pickup_exclude=features["pickup"] if exclude_own_city else None,
            delivery_exclude=features["delivery"] if exclude_own_city else None,
        )
        result = features.copy()
        fill = 0.0
        result["pickup_idw_residual"] = pickup_feature.fillna(fill).to_numpy()
        result["delivery_idw_residual"] = delivery_feature.fillna(fill).to_numpy()
        return result

    def fit(
        self,
        features: pd.DataFrame,
        rpm: pd.Series,
        city_table: pd.DataFrame,
    ) -> "HybridModel":
        self.city_table = city_table
        clean = target_is_clean(rpm)
        fit_features = features.loc[clean].reset_index(drop=True)
        fit_rpm = rpm.loc[clean].reset_index(drop=True)

        self._fit_stage1(fit_features, fit_rpm)
        residuals = fit_rpm - self._fit_predict_stage1(fit_features)
        pickup_table, delivery_table = self._city_tables(fit_features, residuals)
        self.pickup_city_residual = pickup_table
        self.delivery_city_residual = delivery_table

        train_features = self._add_spatial_features(fit_features, exclude_own_city=True)
        self.stage2 = lgb.LGBMRegressor(**self.lgb_params)
        self.stage2.fit(
            stage2_matrix(train_features),
            residuals.to_numpy(),
            categorical_feature=["equipment"],
        )
        return self

    def _fit_predict_stage1(self, features: pd.DataFrame) -> pd.Series:
        assert self.stage1 is not None
        return pd.Series(
            self.stage1.predict(stage1_matrix(features, self.stage1_columns)),
            index=features.index,
        )

    def predict_rpm(self, raw_frame: pd.DataFrame) -> pd.Series:
        """Predict RPM for raw rows that already hold cleaned columns."""
        features = build_features(raw_frame)
        features = self._add_spatial_features(features, exclude_own_city=False)
        stage1 = self._fit_predict_stage1(features)
        assert self.stage2 is not None
        residual = self.stage2.predict(stage2_matrix(features))
        return pd.Series(stage1.to_numpy() + residual, index=features.index)


def naive_baseline_rpm(train: pd.DataFrame) -> float:
    """Sanity floor: the overall median RPM."""
    return float(train["rpm"].median())


def standalone_lgbm(random_state: int = 42) -> lgb.LGBMRegressor:
    """Standalone tree trained on raw features, kept as an ablation."""
    return lgb.LGBMRegressor(
        objective="huber",
        alpha=0.15,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=40,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        n_estimators=700,
        verbose=-1,
        random_state=random_state,
        n_jobs=-1,
    )
