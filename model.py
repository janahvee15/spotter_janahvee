"""Model definitions for freight rate-per-mile (RPM) prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


class FreightRateEnsemble:
    """Blended ExtraTrees + HistGradientBoosting (L1) model predicting RPM."""

    def __init__(self, et_weight: float = 0.75, random_state: int = 42) -> None:
        self.et_weight = et_weight
        self.et = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=24,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=random_state,
        )
        self.hgbr = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=127,
            min_samples_leaf=20,
            random_state=random_state,
        )

    def fit(self, X: pd.DataFrame, y_rpm: pd.Series) -> "FreightRateEnsemble":
        self.et.fit(X, y_rpm)
        self.hgbr.fit(X, y_rpm)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        p_et = self.et.predict(X)
        p_hgbr = self.hgbr.predict(X)
        return self.et_weight * p_et + (1.0 - self.et_weight) * p_hgbr

    def predict_rate(self, X: pd.DataFrame, distance: pd.Series | np.ndarray) -> np.ndarray:
        rpm = self.predict_rpm(X)
        return np.maximum(rpm * np.asarray(distance, dtype=float), 1.0)


def build_baseline_ridge() -> Pipeline:
    """Linear baseline for temporal validation comparison."""
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
