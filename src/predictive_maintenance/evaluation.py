from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from predictive_maintenance.config import load_yaml_config
from predictive_maintenance.data.ingest import (
    OP_SETTING_COLS,
    SENSOR_COLS,
    load_cmapss_split,
    load_cmapss_truth,
)
from predictive_maintenance.data.targets import (
    FAILURE_LABEL_COL,
    RUL_COL,
    add_failure_horizon_label,
    add_rul_target_test,
)
from predictive_maintenance.data.transforms import add_operating_regime, normalize_by_regime
from predictive_maintenance.eval.metrics import (
    anomaly_metrics,
    classification_metrics,
    regression_metrics,
)
from predictive_maintenance.features.timeseries import build_time_series_features


@dataclass
class SubsetEvaluationResult:
    subset: str
    overall_metrics: dict[str, float | str]
    regime_metrics: pd.DataFrame
    diagnostics: pd.DataFrame


def _load_artifact(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact: {path}")
    return joblib.load(path)


def _safe_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                 y_prob: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {
            "pr_auc": np.nan,
            "f1": np.nan,
            "recall": np.nan,
            "precision": np.nan,
            "roc_auc": np.nan
        }
    return classification_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob)


def evaluate_subset_with_artifacts(
    data_dir: str | Path,
    subset: str,
    artifacts_dir: str | Path,
    data_config_path: str | Path = "config/data_config.yaml",
) -> SubsetEvaluationResult:
    """Evaluate trained artifacts on C-MAPSS test split and compute regime robustness metrics."""
    data_cfg = load_yaml_config(data_config_path)
    features_cfg = data_cfg.get("features", {})
    cls_cfg = data_cfg.get("classification", {})
    prep_cfg = data_cfg.get("preprocessing", {})

    rolling_windows = tuple(features_cfg.get("rolling_windows", [5, 15]))
    lags = tuple(features_cfg.get("lags", [1, 3]))
    add_slope = bool(features_cfg.get("add_slope", True))
    horizon = int(cls_cfg.get("failure_horizon_cycles", 30))
    rul_cap = prep_cfg.get("rul_cap")

    test = load_cmapss_split(data_dir=data_dir, subset=subset, split="test")
    truth = load_cmapss_truth(data_dir=data_dir, subset=subset)
    test = add_rul_target_test(test, truth, rul_cap=rul_cap)
    test = add_failure_horizon_label(test, horizon=horizon)

    artifacts_path = Path(artifacts_dir)
    reg_artifact = _load_artifact(artifacts_path /
                                  "rul_regression_model.joblib")
    norm_stats = reg_artifact.get("metadata", {}).get("normalization")

    test = add_operating_regime(test, OP_SETTING_COLS)
    test = normalize_by_regime(test, SENSOR_COLS, stats=norm_stats)
    test = build_time_series_features(
        test,
        sensor_cols=SENSOR_COLS,
        windows=rolling_windows,
        lags=lags,
        add_slope=add_slope,
    )

    cls_artifact = _load_artifact(artifacts_path /
                                  "failure_classification_model.joblib")
    anomaly_artifact = _load_artifact(artifacts_path /
                                      "anomaly_baseline_model.joblib")

    feature_cols = reg_artifact["feature_cols"]
    x_test = test[feature_cols]

    pred_rul = reg_artifact["model"].predict(x_test)
    cls_prob = cls_artifact["model"].predict_proba(x_test)[:, 1]
    cls_threshold = float(
        cls_artifact.get("metadata", {}).get("threshold", 0.5))
    cls_pred = (cls_prob >= cls_threshold).astype("int64")

    anomaly_scores = -anomaly_artifact["model"].decision_function(x_test)
    anomaly_threshold = float(
        anomaly_artifact.get("metadata", {}).get("threshold", 0.0))
    anomaly_pred = (anomaly_scores >= anomaly_threshold).astype("int64")

    diagnostics = test[[
        "unit_id", "cycle", "operating_regime", RUL_COL, FAILURE_LABEL_COL
    ]].copy()
    diagnostics["pred_rul"] = pred_rul
    diagnostics["rul_error"] = diagnostics["pred_rul"] - diagnostics[RUL_COL]
    diagnostics["failure_risk_prob"] = cls_prob
    diagnostics["failure_risk_alert"] = cls_pred
    diagnostics["anomaly_score"] = anomaly_scores
    diagnostics["anomaly_alert"] = anomaly_pred

    y_true_rul = diagnostics[RUL_COL].to_numpy()
    y_pred_rul = diagnostics["pred_rul"].to_numpy()
    y_true_cls = diagnostics[FAILURE_LABEL_COL].to_numpy()
    y_pred_cls = diagnostics["failure_risk_alert"].to_numpy()
    y_prob_cls = diagnostics["failure_risk_prob"].to_numpy()

    reg_metrics = regression_metrics(y_true=y_true_rul, y_pred=y_pred_rul)
    # Standard C-MAPSS benchmark: score only each test engine's last cycle.
    last = diagnostics.sort_values("cycle").groupby("unit_id").tail(1)
    last_metrics = regression_metrics(y_true=last[RUL_COL].to_numpy(),
                                      y_pred=last["pred_rul"].to_numpy())
    cls_metrics = _safe_classification_metrics(y_true=y_true_cls,
                                               y_pred=y_pred_cls,
                                               y_prob=y_prob_cls)
    ano_metrics = anomaly_metrics(
        alert_rul_values=diagnostics.loc[diagnostics["anomaly_alert"] == 1,
                                         RUL_COL].to_numpy(),
        total_points=len(diagnostics),
        alert_count=int(diagnostics["anomaly_alert"].sum()),
    )

    overall_metrics: dict[str, float | str] = {
        "subset": subset,
        "records": float(len(diagnostics)),
        "units": float(diagnostics["unit_id"].nunique()),
        "reg_rmse": reg_metrics["rmse"],
        "reg_mae": reg_metrics["mae"],
        "reg_nasa_score": reg_metrics["nasa_score"],
        "last_cycle_rmse": last_metrics["rmse"],
        "last_cycle_mae": last_metrics["mae"],
        "last_cycle_nasa_score": last_metrics["nasa_score"],
        "cls_pr_auc": cls_metrics["pr_auc"],
        "cls_f1": cls_metrics["f1"],
        "cls_recall": cls_metrics["recall"],
        "cls_precision": cls_metrics["precision"],
        "cls_roc_auc": cls_metrics["roc_auc"],
        "anomaly_alert_rate": ano_metrics["alert_rate"],
        "anomaly_mean_alert_rul": ano_metrics["mean_alert_rul"],
        "anomaly_median_alert_rul": ano_metrics["median_alert_rul"],
    }

    regime_rows: list[dict[str, float | str]] = []
    for regime, regime_df in diagnostics.groupby("operating_regime"):
        regime_reg = regression_metrics(
            y_true=regime_df[RUL_COL].to_numpy(),
            y_pred=regime_df["pred_rul"].to_numpy(),
        )
        regime_cls = _safe_classification_metrics(
            y_true=regime_df[FAILURE_LABEL_COL].to_numpy(),
            y_pred=regime_df["failure_risk_alert"].to_numpy(),
            y_prob=regime_df["failure_risk_prob"].to_numpy(),
        )
        regime_rows.append({
            "subset":
            subset,
            "operating_regime":
            regime,
            "records":
            float(len(regime_df)),
            "units":
            float(regime_df["unit_id"].nunique()),
            "reg_rmse":
            regime_reg["rmse"],
            "reg_mae":
            regime_reg["mae"],
            "cls_pr_auc":
            regime_cls["pr_auc"],
            "cls_f1":
            regime_cls["f1"],
            "alert_rate":
            float(regime_df["anomaly_alert"].mean()),
        })

    regime_metrics = pd.DataFrame(regime_rows).sort_values(
        ["subset", "operating_regime"])
    return SubsetEvaluationResult(
        subset=subset,
        overall_metrics=overall_metrics,
        regime_metrics=regime_metrics,
        diagnostics=diagnostics,
    )
