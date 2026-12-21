from __future__ import annotations

import numpy as np
import pandas as pd

from predictive_maintenance.data.transforms import (
    add_operating_regime,
    fit_regime_stats,
    normalize_by_regime,
)

SENSORS = ["sensor_1", "sensor_2"]
OPS = ["op_setting_1", "op_setting_2", "op_setting_3"]


def _frame(values: list[float], op: float = 0.0) -> pd.DataFrame:
    frame = pd.DataFrame({
        "op_setting_1": op,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensor_1": values,
        "sensor_2": [v * 2 for v in values],
    })
    return add_operating_regime(frame, OPS)


def test_test_data_is_scaled_with_training_stats() -> None:
    train = _frame([0.0, 2.0, 4.0])
    stats = fit_regime_stats(train, SENSORS)

    # A test engine cut off early only shows the low readings.
    test = normalize_by_regime(_frame([0.0, 1.0]), SENSORS, stats=stats)

    assert np.allclose(test["sensor_1"], [-1.0, -0.5])
    assert np.allclose(test["sensor_2"], [-1.0, -0.5])


def test_unseen_regime_falls_back_to_global_stats() -> None:
    train = pd.concat([_frame([0.0, 2.0], op=0.0), _frame([10.0, 12.0], op=0.5)])
    stats = fit_regime_stats(train, SENSORS)

    test = normalize_by_regime(_frame([6.0], op=0.9), SENSORS, stats=stats)

    global_mean = train["sensor_1"].mean()
    global_std = train["sensor_1"].std()
    assert np.isclose(test["sensor_1"].iloc[0], (6.0 - global_mean) / global_std)


def test_without_stats_each_frame_uses_its_own() -> None:
    frame = normalize_by_regime(_frame([1.0, 3.0]), SENSORS)
    assert np.allclose(frame["sensor_1"], [-np.sqrt(0.5), np.sqrt(0.5)])


def test_negative_zero_settings_share_a_regime() -> None:
    frame = pd.DataFrame({
        "op_setting_1": [0.0004, -0.0003],
        "op_setting_2": [-0.0002, 0.0001],
        "op_setting_3": [100.0, 100.0],
    })
    regimes = add_operating_regime(frame, OPS)["operating_regime"]
    assert regimes.nunique() == 1


def test_mach_025_is_one_regime() -> None:
    frame = pd.DataFrame({
        "op_setting_1": [9.998, 10.008, 41.998, 42.004],
        "op_setting_2": [0.2501, 0.2519, 0.8401, 0.8418],
        "op_setting_3": [100.0, 100.0, 100.0, 100.0],
    })
    regimes = add_operating_regime(frame, OPS)["operating_regime"]
    assert regimes.tolist() == ["10.0_0.25_100.0"] * 2 + ["42.0_0.84_100.0"] * 2
