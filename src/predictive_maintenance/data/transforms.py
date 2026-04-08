from __future__ import annotations

import pandas as pd


def add_operating_regime(frame: pd.DataFrame,
                         op_cols: list[str]) -> pd.DataFrame:
    """Create a coarse operating regime key from rounded operating settings."""
    transformed = frame.copy()
    rounded = transformed[op_cols].round(1).astype(str)
    transformed["operating_regime"] = rounded.agg("_".join, axis=1)
    return transformed


def normalize_by_regime(
    frame: pd.DataFrame,
    sensor_cols: list[str],
    regime_col: str = "operating_regime",
) -> pd.DataFrame:
    """Apply z-score normalization per regime, then fall back to global normalization."""
    transformed = frame.copy()
    for col in sensor_cols:
        grouped = transformed.groupby(regime_col)[col]
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, 1.0)
        transformed[col] = (transformed[col] - mean) / std
        fallback = (transformed[col] -
                    transformed[col].mean()) / (transformed[col].std() or 1.0)
        transformed[col] = transformed[col].fillna(fallback)
    return transformed
