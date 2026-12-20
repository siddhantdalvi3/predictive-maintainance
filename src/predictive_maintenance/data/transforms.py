from __future__ import annotations

import pandas as pd


def add_operating_regime(frame: pd.DataFrame,
                         op_cols: list[str]) -> pd.DataFrame:
    """Create a coarse operating regime key from rounded operating settings."""
    transformed = frame.copy()
    rounded = transformed[op_cols].round(1).astype(str)
    transformed["operating_regime"] = rounded.agg("_".join, axis=1)
    return transformed


def fit_regime_stats(
    frame: pd.DataFrame,
    sensor_cols: list[str],
    regime_col: str = "operating_regime",
) -> dict:
    """Learn per-regime and global sensor means and standard deviations."""
    grouped = frame.groupby(regime_col)[sensor_cols]
    return {
        "regime_mean": grouped.mean(),
        "regime_std": grouped.std().fillna(1.0).replace(0, 1.0),
        "global_mean": frame[sensor_cols].mean(),
        "global_std": frame[sensor_cols].std().fillna(1.0).replace(0, 1.0),
    }


def apply_regime_stats(
    frame: pd.DataFrame,
    sensor_cols: list[str],
    stats: dict,
    regime_col: str = "operating_regime",
) -> pd.DataFrame:
    """Z-score sensors with stats learned on training data.

    Regimes that were not seen in training fall back to the global stats.
    """
    transformed = frame.copy()
    regimes = transformed[regime_col]
    mean = stats["regime_mean"].reindex(regimes)[sensor_cols].to_numpy(dtype=float, copy=True)
    std = stats["regime_std"].reindex(regimes)[sensor_cols].to_numpy(dtype=float, copy=True)
    unseen = ~regimes.isin(stats["regime_mean"].index).to_numpy()
    mean[unseen] = stats["global_mean"][sensor_cols].to_numpy()
    std[unseen] = stats["global_std"][sensor_cols].to_numpy()
    transformed[sensor_cols] = (transformed[sensor_cols].to_numpy() - mean) / std
    return transformed


def normalize_by_regime(
    frame: pd.DataFrame,
    sensor_cols: list[str],
    regime_col: str = "operating_regime",
    stats: dict | None = None,
) -> pd.DataFrame:
    """Z-score sensors per operating regime.

    Pass the stats learned on training data when transforming test or new data,
    so every split is scaled the same way.
    """
    if stats is None:
        stats = fit_regime_stats(frame, sensor_cols, regime_col)
    return apply_regime_stats(frame, sensor_cols, stats, regime_col)
