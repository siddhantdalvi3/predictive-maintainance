from __future__ import annotations

import pandas as pd

from predictive_maintenance.data.targets import add_failure_horizon_label, add_rul_target_train


def test_add_rul_target_train() -> None:
    frame = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
    })
    out = add_rul_target_train(frame)

    assert out.loc[out["unit_id"] == 1, "rul"].tolist() == [2, 1, 0]
    assert out.loc[out["unit_id"] == 2, "rul"].tolist() == [1, 0]


def test_add_failure_horizon_label() -> None:
    frame = pd.DataFrame({"rul": [45, 30, 10, 0]})
    out = add_failure_horizon_label(frame, horizon=30)
    assert out["fail_within_horizon"].tolist() == [0, 1, 1, 1]
