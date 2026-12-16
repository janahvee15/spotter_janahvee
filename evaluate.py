"""Temporal validation and model benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from .data import RPM_LOWER_BOUND, RPM_UPPER_BOUND, filter_clean_training_rows
from .features import build_features
from .model import FreightRateEnsemble, build_baseline_ridge


@dataclass
class ValidationResult:
    model_name: str
    all_mae: float
    all_rmse: float
    clean_mae: float
    clean_rmse: float
    clean_mape: float
    clean_r2: float


def compute_metrics(
    model_name: str, y_true: np.ndarray, y_pred: np.ndarray, clean_mask: np.ndarray
) -> ValidationResult:
    """Compute regression metrics on both full and outlier-free validation sets."""
    yt_c = y_true[clean_mask]
    yp_c = y_pred[clean_mask]
    mape_c = float(np.mean(np.abs((yt_c - yp_c) / yt_c)) * 100.0)
    return ValidationResult(
        model_name=model_name,
        all_mae=float(mean_absolute_error(y_true, y_pred)),
        all_rmse=float(root_mean_squared_error(y_true, y_pred)),
        clean_mae=float(mean_absolute_error(yt_c, yp_c)),
        clean_rmse=float(root_mean_squared_error(yt_c, yp_c)),
        clean_mape=mape_c,
        clean_r2=float(r2_score(yt_c, yp_c)),
    )


def run_temporal_validation(
    train_df: pd.DataFrame, split_date: str = "2025-09-01"
) -> list[ValidationResult]:
    """Evaluate models using a strict temporal holdout (Jan-Aug -> Sep-Oct)."""
    dates = pd.to_datetime(train_df["date"])
    tr_raw = train_df.loc[dates < split_date].copy()
    va_raw = train_df.loc[dates >= split_date].copy()

    tr_clean = filter_clean_training_rows(tr_raw)
    weight_median = float(tr_clean["weight"].abs().median())
    daily_mi = tr_raw.groupby("date")["market_index"].mean()

    X_tr = build_features(tr_clean, daily_market_index=daily_mi, weight_median=weight_median)
    y_tr_rpm = tr_clean["posted_rate"] / tr_clean["distance"]

    va_daily_mi = va_raw.groupby("date")["market_index"].mean()
    X_va = build_features(va_raw, daily_market_index=va_daily_mi, weight_median=weight_median)
    y_va_rate = va_raw["posted_rate"].to_numpy()
    va_rpm = y_va_rate / va_raw["distance"].to_numpy()
    clean_mask = (va_rpm >= RPM_LOWER_BOUND) & (va_rpm <= RPM_UPPER_BOUND)

    results: list[ValidationResult] = []

    ridge = build_baseline_ridge()
    ridge.fit(X_tr, y_tr_rpm)
    ridge_pred = np.maximum(ridge.predict(X_va) * va_raw["distance"].to_numpy(), 1.0)
    results.append(compute_metrics("Ridge Baseline", y_va_rate, ridge_pred, clean_mask))

    ensemble = FreightRateEnsemble(et_weight=0.75, random_state=42)
    ensemble.fit(X_tr, y_tr_rpm)

    et_pred = np.maximum(ensemble.et.predict(X_va) * va_raw["distance"].to_numpy(), 1.0)
    results.append(compute_metrics("ExtraTrees", y_va_rate, et_pred, clean_mask))

    hgbr_pred = np.maximum(ensemble.hgbr.predict(X_va) * va_raw["distance"].to_numpy(), 1.0)
    results.append(compute_metrics("HistGBR (L1)", y_va_rate, hgbr_pred, clean_mask))

    ens_pred = ensemble.predict_rate(X_va, va_raw["distance"].to_numpy())
    results.append(compute_metrics("Ensemble (0.75 ET + 0.25 HGBR)", y_va_rate, ens_pred, clean_mask))

    return results
