from __future__ import annotations

import pandas as pd


def add_operating_regime(
    frame: pd.DataFrame,
    op_cols: list[str],
    decimals: tuple[int, ...] = (0, 2, 0),
) -> pd.DataFrame:
    """Key each row by its operating condition, from rounded operating settings.

    C-MAPSS has six conditions, such as altitude 10 with Mach 0.25. Each setting
    is rounded to the precision that separates them without splitting one.
    """
    transformed = frame.copy()
    rounded = pd.DataFrame({
        col: transformed[col].round(places) for col, places in zip(op_cols, decimals, strict=True)
    })
    # Adding 0.0 turns -0.0 into 0.0, so tiny negative settings join their regime.
    transformed["operating_regime"] = (rounded + 0.0).astype(str).agg("_".join, axis=1)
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
