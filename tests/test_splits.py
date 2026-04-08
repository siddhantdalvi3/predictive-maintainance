from __future__ import annotations

import pandas as pd

from predictive_maintenance.data.splits import group_train_validation_split


def test_group_split_has_no_unit_overlap() -> None:
    frame = pd.DataFrame({
        "unit_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "cycle": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
        "sensor_1": [0.1] * 10,
    })

    train, val = group_train_validation_split(frame,
                                              validation_size=0.4,
                                              random_state=42)
    train_units = set(train["unit_id"].unique())
    val_units = set(val["unit_id"].unique())

    assert train_units
    assert val_units
    assert train_units.isdisjoint(val_units)
