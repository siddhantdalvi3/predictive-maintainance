from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def build_time_series_features(
        frame: pd.DataFrame,
        sensor_cols: Iterable[str],
        group_col: str = "unit_id",
        windows: tuple[int, ...] = (5, 15),
        lags: tuple[int, ...] = (1, 3),
        add_slope: bool = True,
) -> pd.DataFrame:
    """Build lagged and rolling features from ordered sensor time-series."""
    featured = frame.copy().sort_values([group_col,
                                         "cycle"]).reset_index(drop=True)
    sensor_cols = list(sensor_cols)

    grouped = featured.groupby(group_col, sort=False)
    engineered: dict[str, pd.Series] = {}

    for col in sensor_cols:
        engineered[f"{col}_diff1"] = grouped[col].diff().fillna(0.0)

        for lag in lags:
            engineered[f"{col}_lag_{lag}"] = grouped[col].shift(lag)

        for window in windows:
            rolling = grouped[col].rolling(window=window, min_periods=1)
            engineered[f"{col}_roll_mean_{window}"] = rolling.mean(
            ).reset_index(level=0, drop=True)
            engineered[f"{col}_roll_std_{window}"] = (
                rolling.std().reset_index(level=0, drop=True).fillna(0.0))
            if add_slope and window > 1:
                prev = grouped[col].shift(window - 1)
                engineered[f"{col}_slope_{window}"] = (
                    featured[col] - prev) / float(window - 1)

    if engineered:
        featured = pd.concat(
            [featured,
             pd.DataFrame(engineered, index=featured.index)], axis=1)

    numeric_cols = featured.select_dtypes(include=[np.number]).columns
    featured[numeric_cols] = featured[numeric_cols].replace([np.inf, -np.inf],
                                                            np.nan)
    featured[numeric_cols] = featured.groupby(group_col)[
        numeric_cols].transform(lambda series: series.bfill().ffill())
    featured[numeric_cols] = featured[numeric_cols].fillna(0.0)
    return featured


def get_model_feature_columns(frame: pd.DataFrame,
                              exclude: set[str] | None = None) -> list[str]:
    """Return numeric model features excluding identifier/target columns."""
    default_exclude = {"unit_id", "cycle", "rul", "fail_within_horizon"}
    if exclude:
        default_exclude |= exclude

    candidate_cols = frame.select_dtypes(include=[np.number]).columns
    return [col for col in candidate_cols if col not in default_exclude]
