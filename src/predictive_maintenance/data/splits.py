from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def group_train_validation_split(
    frame: pd.DataFrame,
    group_col: str = "unit_id",
    validation_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe into train/validation without unit leakage."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(frame, groups=frame[group_col]))
    train_frame = frame.iloc[train_idx].sort_values([group_col, "cycle"]).reset_index(drop=True)
    val_frame = frame.iloc[val_idx].sort_values([group_col, "cycle"]).reset_index(drop=True)
    return train_frame, val_frame
