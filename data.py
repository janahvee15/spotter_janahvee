"""Data loading, cleaning, and enrichment utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

RPM_LOWER_BOUND = 1.2
RPM_UPPER_BOUND = 4.5


def load_datasets(
    base_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CSV datasets from the project directory."""
    train_df = pd.read_csv(base_dir / "train-test.csv")
    val_df = pd.read_csv(base_dir / "validation.csv")
    template_df = pd.read_csv(base_dir / "validation-predictions-template.csv")
    december_df = pd.read_csv(base_dir / "december-chart-inputs.csv")
    return train_df, val_df, template_df, december_df


def filter_clean_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove extreme target-rate corruptions (~1.3% of rows) from training data.

    In train-test.csv, ~650 rows have posted_rate / distance < 1.0 or > 5.0
    (up to 14.1 $/mi or down to 0.33 $/mi), which distort squared-error training.
    """
    rpm = df["posted_rate"] / df["distance"]
    mask = (rpm >= RPM_LOWER_BOUND) & (rpm <= RPM_UPPER_BOUND)
    return df.loc[mask].copy()


def build_daily_market_index_map(*frames: pd.DataFrame) -> pd.Series:
    """Compute daily mean market_index across provided dataframes."""
    combined = pd.concat(
        [f[["date", "market_index"]] for f in frames if "market_index" in f.columns],
        ignore_index=True,
    )
    return combined.groupby("date")["market_index"].mean()


def build_city_coords_map(*frames: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Extract deterministic city -> (lat, lon) mapping from datasets."""
    coords: dict[str, tuple[float, float]] = {}
    for frame in frames:
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(frame.columns):
            p = frame[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates("pickup")
            for _, row in p.iterrows():
                coords[str(row["pickup"])] = (
                    float(row["pickup_lat"]),
                    float(row["pickup_lon"]),
                )
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(frame.columns):
            d = frame[["delivery", "delivery_lat", "delivery_lon"]].drop_duplicates(
                "delivery"
            )
            for _, row in d.iterrows():
                coords[str(row["delivery"])] = (
                    float(row["delivery_lat"]),
                    float(row["delivery_lon"]),
                )
    return coords


def enrich_december_inputs(
    december_df: pd.DataFrame,
    city_coords: dict[str, tuple[float, float]],
    daily_market_index: pd.Series,
) -> pd.DataFrame:
    """Attach city coordinates and daily market_index to december-chart-inputs.csv."""
    enriched = december_df.copy()
    enriched["pickup_lat"] = enriched["pickup"].map(lambda c: city_coords[c][0])
    enriched["pickup_lon"] = enriched["pickup"].map(lambda c: city_coords[c][1])
    enriched["delivery_lat"] = enriched["delivery"].map(lambda c: city_coords[c][0])
    enriched["delivery_lon"] = enriched["delivery"].map(lambda c: city_coords[c][1])
    enriched["market_index"] = enriched["date"].map(daily_market_index)
    return enriched
