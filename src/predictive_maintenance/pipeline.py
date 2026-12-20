from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from predictive_maintenance.config import load_yaml_config
from predictive_maintenance.data.ingest import (
    OP_SETTING_COLS,
    SENSOR_COLS,
    load_cmapss_split,
)
from predictive_maintenance.data.splits import group_train_validation_split
from predictive_maintenance.data.targets import (
    FAILURE_LABEL_COL,
    RUL_COL,
    add_failure_horizon_label,
    add_rul_target_train,
)
from predictive_maintenance.data.transforms import (
    add_operating_regime,
    fit_regime_stats,
    normalize_by_regime,
)
from predictive_maintenance.eval.roi import RoiConfig, estimate_policy_roi
from predictive_maintenance.features.timeseries import (
    build_time_series_features,
    get_model_feature_columns,
)
from predictive_maintenance.models.common import append_experiment_log, save_model_artifact
from predictive_maintenance.models.train_anomaly import train_anomaly_baseline
from predictive_maintenance.models.train_classification import train_failure_classifier_models
from predictive_maintenance.models.train_regression import train_rul_regression_models


def _prepare_features(
    frame,
    rolling_windows: tuple[int, ...],
    lags: tuple[int, ...],
    add_slope: bool,
    stats: dict,
):
    prepared = add_operating_regime(frame, OP_SETTING_COLS)
    prepared = normalize_by_regime(prepared, SENSOR_COLS, stats=stats)
    prepared = build_time_series_features(
        prepared,
        sensor_cols=SENSOR_COLS,
        windows=rolling_windows,
        lags=lags,
        add_slope=add_slope,
    )
    return prepared


def run_training_pipeline(
    data_dir: str | Path,
    subset: str = "FD001",
    output_dir: str | Path = "models",
    data_config_path: str | Path = "config/data_config.yaml",
    model_config_path: str | Path = "config/model_config.yaml",
) -> dict[str, Any]:
    data_cfg = load_yaml_config(data_config_path)
    model_cfg = load_yaml_config(model_config_path)

    features_cfg = data_cfg.get("features", {})
    split_cfg = data_cfg.get("split", {})
    cls_cfg = data_cfg.get("classification", {})
    prep_cfg = data_cfg.get("preprocessing", {})

    rolling_windows = tuple(features_cfg.get("rolling_windows", [5, 15]))
    lags = tuple(features_cfg.get("lags", [1, 3]))
    add_slope = bool(features_cfg.get("add_slope", True))
    validation_size = float(split_cfg.get("validation_size", 0.2))
    random_state = int(split_cfg.get("random_state", 42))
    horizon = int(cls_cfg.get("failure_horizon_cycles", 30))
    rul_cap = prep_cfg.get("rul_cap")

    train = load_cmapss_split(data_dir=data_dir, subset=subset, split="train")
    train = add_rul_target_train(train, rul_cap=rul_cap)
    norm_stats = fit_regime_stats(add_operating_regime(train, OP_SETTING_COLS), SENSOR_COLS)
    train = _prepare_features(train, rolling_windows, lags, add_slope, norm_stats)

    train_frame, val_frame = group_train_validation_split(
        train,
        group_col="unit_id",
        validation_size=validation_size,
        random_state=random_state,
    )

    train_frame = add_failure_horizon_label(train_frame, horizon=horizon)
    val_frame = add_failure_horizon_label(val_frame, horizon=horizon)

    feature_cols = get_model_feature_columns(train_frame)

    reg_cfg = model_cfg.get("regression", {})
    cls_model_cfg = model_cfg.get("classification", {})
    ano_cfg = model_cfg.get("anomaly", {})

    reg_results, reg_best = train_rul_regression_models(
        train_frame=train_frame,
        val_frame=val_frame,
        feature_cols=feature_cols,
        target_col=RUL_COL,
        random_state=int(reg_cfg.get("random_state", random_state)),
        use_xgboost=bool(reg_cfg.get("use_xgboost", True)),
        xgb_params=reg_cfg.get("xgb_params", {}),
    )

    cls_results, cls_best = train_failure_classifier_models(
        train_frame=train_frame,
        val_frame=val_frame,
        feature_cols=feature_cols,
        target_col=FAILURE_LABEL_COL,
        random_state=int(cls_model_cfg.get("random_state", random_state)),
        use_xgboost=bool(cls_model_cfg.get("use_xgboost", True)),
        xgb_params=cls_model_cfg.get("xgb_params", {}),
        decision_threshold=0.5,
    )

    anomaly_result = train_anomaly_baseline(
        train_frame=train_frame,
        val_frame=val_frame,
        feature_cols=feature_cols,
        healthy_rul_threshold=int(ano_cfg.get("healthy_rul_threshold", 80)),
        contamination=float(ano_cfg.get("contamination", 0.03)),
        threshold_quantile=float(
            ano_cfg.get("anomaly_threshold_quantile", 0.98)),
        random_state=int(ano_cfg.get("random_state", random_state)),
    )

    output_path = Path(output_dir)
    reg_artifact = save_model_artifact(
        output_dir=output_path,
        artifact_name="rul_regression_model",
        model=reg_best.model,
        feature_cols=feature_cols,
        metrics=reg_best.metrics,
        metadata={"best_model_name": reg_best.model_name, "normalization": norm_stats},
    )
    cls_artifact = save_model_artifact(
        output_dir=output_path,
        artifact_name="failure_classification_model",
        model=cls_best.model,
        feature_cols=feature_cols,
        metrics=cls_best.metrics,
        metadata={
            "best_model_name": cls_best.model_name,
            "threshold": cls_best.threshold
        },
    )
    anomaly_artifact = save_model_artifact(
        output_dir=output_path,
        artifact_name="anomaly_baseline_model",
        model=anomaly_result.model,
        feature_cols=feature_cols,
        metrics=anomaly_result.metrics,
        metadata={"threshold": anomaly_result.threshold},
    )

    val_eval = val_frame[["unit_id", "cycle", RUL_COL]].copy()
    val_eval["pred_rul"] = reg_best.model.predict(val_frame[feature_cols])

    roi_cfg = model_cfg.get("roi", {})
    roi = estimate_policy_roi(
        frame=val_eval,
        config=RoiConfig(
            preventive_cost=float(roi_cfg.get("preventive_cost", 12000.0)),
            failure_cost=float(roi_cfg.get("failure_cost", 85000.0)),
            downtime_cost_per_hour=float(
                roi_cfg.get("downtime_cost_per_hour", 2500.0)),
            preventive_downtime_hours=float(
                roi_cfg.get("preventive_downtime_hours", 6.0)),
            failure_downtime_hours=float(
                roi_cfg.get("failure_downtime_hours", 30.0)),
            action_rul_threshold=float(
                roi_cfg.get("action_rul_threshold", 25.0)),
        ),
    )

    experiment_rows: list[dict[str, Any]] = []
    for item in reg_results:
        experiment_rows.append({
            "track": "regression",
            "model_name": item.model_name,
            **item.metrics,
        })
    for item in cls_results:
        experiment_rows.append({
            "track": "classification",
            "model_name": item.model_name,
            **item.metrics,
        })
    experiment_rows.append({
        "track":
        "anomaly",
        "model_name":
        anomaly_result.model_name,
        **anomaly_result.metrics,
        "threshold":
        anomaly_result.threshold,
    })

    experiment_log = append_experiment_log(output_path, experiment_rows)

    summary = {
        "subset": subset,
        "records": int(len(train)),
        "units": int(train["unit_id"].nunique()),
        "feature_count": int(len(feature_cols)),
        "best_regression": {
            "model": reg_best.model_name,
            **reg_best.metrics
        },
        "best_classification": {
            "model": cls_best.model_name,
            **cls_best.metrics
        },
        "anomaly": asdict(anomaly_result),
        "roi": roi,
        "artifacts": {
            "regression": str(reg_artifact),
            "classification": str(cls_artifact),
            "anomaly": str(anomaly_artifact),
            "experiment_log": str(experiment_log),
        },
    }

    # Remove non-serializable model object nested in anomaly dataclass dump.
    summary["anomaly"].pop("model", None)

    with (output_path / "training_summary.json").open(
            "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    # Print-safe summary values by casting numerics.
    summary["roi"] = {
        key:
        float(value) if isinstance(value, (int, float, np.floating)) else value
        for key, value in roi.items()
    }
    return summary
