from __future__ import annotations

from pathlib import Path

import pandas as pd

UNIT_COL = "unit_id"
CYCLE_COL = "cycle"
OP_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{idx}" for idx in range(1, 22)]
BASE_COLUMNS = [UNIT_COL, CYCLE_COL, *OP_SETTING_COLS, *SENSOR_COLS]


def _read_space_separated(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # C-MAPSS files often have trailing blank columns caused by spacing.
    frame = frame.dropna(axis=1, how="all")
    return frame


def load_cmapss_split(data_dir: str | Path, subset: str,
                      split: str) -> pd.DataFrame:
    """Load one C-MAPSS split file into a typed dataframe."""
    if split not in {"train", "test"}:
        raise ValueError("split must be one of: train, test")

    data_path = Path(data_dir) / f"{split}_{subset}.txt"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing C-MAPSS file: {data_path}")

    frame = _read_space_separated(data_path)
    if frame.shape[1] < len(BASE_COLUMNS):
        raise ValueError(
            f"Unexpected schema in {data_path}. Expected at least {len(BASE_COLUMNS)} columns, "
            f"found {frame.shape[1]}")

    frame = frame.iloc[:, :len(BASE_COLUMNS)].copy()
    frame.columns = BASE_COLUMNS
    frame[UNIT_COL] = frame[UNIT_COL].astype("int64")
    frame[CYCLE_COL] = frame[CYCLE_COL].astype("int64")
    return frame.sort_values([UNIT_COL, CYCLE_COL]).reset_index(drop=True)


def load_cmapss_truth(data_dir: str | Path, subset: str) -> pd.DataFrame:
    """Load the C-MAPSS test truth file with per-unit final RUL offsets."""
    truth_path = Path(data_dir) / f"RUL_{subset}.txt"
    if not truth_path.exists():
        raise FileNotFoundError(f"Missing C-MAPSS truth file: {truth_path}")

    truth = _read_space_separated(truth_path)
    if truth.empty:
        raise ValueError(f"Truth file is empty: {truth_path}")

    truth = truth.iloc[:, :1].copy()
    truth.columns = ["final_rul"]
    truth["unit_id"] = range(1, len(truth) + 1)
    truth["final_rul"] = truth["final_rul"].astype("int64")
    return truth[["unit_id", "final_rul"]]
