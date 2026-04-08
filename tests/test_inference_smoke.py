from __future__ import annotations

import numpy as np
import pandas as pd

from predictive_maintenance.data.ingest import OP_SETTING_COLS, SENSOR_COLS
from predictive_maintenance.data.splits import group_train_validation_split
from predictive_maintenance.data.targets import add_failure_horizon_label, add_rul_target_train
from predictive_maintenance.data.transforms import add_operating_regime, normalize_by_regime
from predictive_maintenance.features.timeseries import (
    build_time_series_features,
    get_model_feature_columns,
)
from predictive_maintenance.models.train_anomaly import train_anomaly_baseline
from predictive_maintenance.models.train_classification import train_failure_classifier_models
from predictive_maintenance.models.train_regression import train_rul_regression_models


def _synthetic_frame(units: int = 12, cycles: int = 35) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for unit_id in range(1, units + 1):
        for cycle in range(1, cycles + 1):
            progress = cycle / cycles
            row = {
                "unit_id": unit_id,
                "cycle": cycle,
                "op_setting_1": 0.1 * ((unit_id % 3) + 1),
                "op_setting_2": 0.2 * ((unit_id % 2) + 1),
                "op_setting_3": 1.0,
            }
            for idx, sensor in enumerate(SENSOR_COLS, start=1):
                trend = progress * (idx % 5) * 0.2
                noise = rng.normal(0.0, 0.03)
                row[sensor] = 1.0 + trend + noise
            rows.append(row)
    return pd.DataFrame(rows)


def test_smoke_train_and_predict() -> None:
    frame = _synthetic_frame()
    frame = add_rul_target_train(frame, rul_cap=130)
    frame = add_failure_horizon_label(frame, horizon=15)
    frame = add_operating_regime(frame, OP_SETTING_COLS)
    frame = normalize_by_regime(frame, SENSOR_COLS)
    frame = build_time_series_features(frame, sensor_cols=SENSOR_COLS)

    train_frame, val_frame = group_train_validation_split(
        frame,
        validation_size=0.25,
        random_state=42,
    )
    train_frame = add_failure_horizon_label(train_frame, horizon=15)
    val_frame = add_failure_horizon_label(val_frame, horizon=15)

    feature_cols = get_model_feature_columns(frame)

    _, reg_best = train_rul_regression_models(
        train_frame,
        val_frame,
        feature_cols=feature_cols,
        use_xgboost=False,
    )
    _, cls_best = train_failure_classifier_models(
        train_frame,
        val_frame,
        feature_cols=feature_cols,
        use_xgboost=False,
    )
    ano_result = train_anomaly_baseline(
        train_frame,
        val_frame,
        feature_cols=feature_cols,
    )

    reg_pred = reg_best.model.predict(val_frame[feature_cols])
    cls_prob = cls_best.model.predict_proba(val_frame[feature_cols])[:, 1]
    ano_scores = -ano_result.model.decision_function(val_frame[feature_cols])

    assert len(reg_pred) == len(val_frame)
    assert len(cls_prob) == len(val_frame)
    assert len(ano_scores) == len(val_frame)
    assert np.isfinite(reg_pred).all()
    assert np.isfinite(cls_prob).all()
    assert np.isfinite(ano_scores).all()
