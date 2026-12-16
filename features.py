"""Feature engineering for freight rate-per-mile (RPM) prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_TYPES = ("Dry Van", "Reefer", "Flatbed")
DEFAULT_WEIGHT_MEDIAN = 31500.0


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    earth_radius_miles = 3958.8
    r_lat1, r_lon1, r_lat2, r_lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(a))


def build_features(
    frame: pd.DataFrame,
    daily_market_index: pd.Series | None = None,
    weight_median: float = DEFAULT_WEIGHT_MEDIAN,
) -> pd.DataFrame:
    """Transform raw load rows into model-ready numeric features.

    Key design choices:
    - Excludes `quote_signal` because its correlation with RPM flips sign across
      months (+0.99 in Jan/Feb/Jun/Sep vs -0.99 in Apr/May/Jul/Oct, 0.00 in Aug).
    - Uses geographic coordinates rather than city names so the 8 unseen cities
      in validation.csv generalize cleanly.
    - Fixes negative weights via abs(weight) and imputes missing values.
    - Uses cyclical day-of-year and day-of-week encodings so tree models
      extrapolate smoothly into Nov-Dec.
    """
    out = pd.DataFrame(index=frame.index)

    # Distance features
    dist = frame["distance"].astype(float)
    out["distance"] = dist
    out["log_distance"] = np.log1p(dist)
    out["inv_distance"] = 1.0 / np.maximum(dist, 1.0)

    # Weight cleaning: fix sign-flipped negative values and impute missing
    w_raw = frame["weight"].astype(float)
    out["weight_missing"] = w_raw.isna().astype(float)
    out["weight_was_neg"] = (w_raw < 0).astype(float)
    out["weight"] = w_raw.abs().fillna(weight_median)

    # Market index cleaning: impute missing with daily mean
    mi_raw = frame["market_index"].astype(float)
    out["market_index_missing"] = mi_raw.isna().astype(float)
    if daily_market_index is not None:
        fallback_mi = frame["date"].map(daily_market_index)
    else:
        fallback_mi = frame.groupby("date")["market_index"].transform("mean")
    out["market_index"] = mi_raw.fillna(fallback_mi).fillna(1.0)

    # Geographic & lane geometry features
    plat, plon = frame["pickup_lat"].astype(float), frame["pickup_lon"].astype(float)
    dlat, dlon = frame["delivery_lat"].astype(float), frame["delivery_lon"].astype(float)
    out["pickup_lat"] = plat
    out["pickup_lon"] = plon
    out["delivery_lat"] = dlat
    out["delivery_lon"] = dlon
    out["delta_lat"] = dlat - plat
    out["delta_lon"] = dlon - plon
    out["abs_delta_lat"] = np.abs(dlat - plat)
    out["abs_delta_lon"] = np.abs(dlon - plon)
    hav = haversine_miles(plat, plon, dlat, dlon)
    out["haversine_dist"] = hav
    out["circuity"] = dist / np.maximum(hav, 1.0)
    out["bearing_sin"] = np.sin(np.radians(dlon - plon)) * np.cos(np.radians(dlat))

    # Equipment one-hot encoding
    for eq in EQUIPMENT_TYPES:
        out[f"eq_{eq}"] = (frame["equipment"] == eq).astype(float)

    # Cyclical temporal features
    dt = pd.to_datetime(frame["date"])
    dow = dt.dt.dayofweek
    doy = dt.dt.dayofyear
    out["dow"] = dow.astype(float)
    out["is_weekend"] = (dow >= 5).astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
    out["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)

    return out
