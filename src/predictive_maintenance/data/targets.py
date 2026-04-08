from __future__ import annotations

import pandas as pd

from predictive_maintenance.data.ingest import CYCLE_COL, UNIT_COL

RUL_COL = "rul"
FAILURE_LABEL_COL = "fail_within_horizon"


def add_rul_target_train(
    frame: pd.DataFrame,
    unit_col: str = UNIT_COL,
    cycle_col: str = CYCLE_COL,
    rul_col: str = RUL_COL,
    rul_cap: int | None = None,
) -> pd.DataFrame:
    """Compute train RUL as remaining cycles to each unit's final cycle."""
    labeled = frame.copy()
    max_cycles = labeled.groupby(unit_col)[cycle_col].transform("max")
    labeled[rul_col] = max_cycles - labeled[cycle_col]
    if rul_cap is not None:
        labeled[rul_col] = labeled[rul_col].clip(upper=rul_cap)
    return labeled


def add_rul_target_test(
    test_frame: pd.DataFrame,
    truth_frame: pd.DataFrame,
    unit_col: str = UNIT_COL,
    cycle_col: str = CYCLE_COL,
    rul_col: str = RUL_COL,
    truth_col: str = "final_rul",
    rul_cap: int | None = None,
) -> pd.DataFrame:
    """Compute test RUL using truth offsets in C-MAPSS convention."""
    merged = test_frame.merge(
        truth_frame[[unit_col, truth_col]],
        on=unit_col,
        how="left",
        validate="many_to_one",
    )
    if merged[truth_col].isna().any():
        missing_units = merged.loc[merged[truth_col].isna(),
                                   unit_col].unique().tolist()
        raise ValueError(
            f"Missing truth RUL values for units: {missing_units}")

    max_cycles = merged.groupby(unit_col)[cycle_col].transform("max")
    merged[rul_col] = (max_cycles - merged[cycle_col]) + merged[truth_col]
    merged = merged.drop(columns=[truth_col])
    if rul_cap is not None:
        merged[rul_col] = merged[rul_col].clip(upper=rul_cap)
    return merged


def add_failure_horizon_label(
    frame: pd.DataFrame,
    horizon: int,
    rul_col: str = RUL_COL,
    label_col: str = FAILURE_LABEL_COL,
) -> pd.DataFrame:
    """Add binary label for whether failure occurs within horizon cycles."""
    labeled = frame.copy()
    labeled[label_col] = (labeled[rul_col] <= horizon).astype("int64")
    return labeled
