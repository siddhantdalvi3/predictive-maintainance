from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the NASA turbofan RUL score (lower is better)."""
    error = y_pred - y_true
    score = np.where(error < 0,
                     np.exp(-error / 13.0) - 1.0,
                     np.exp(error / 10.0) - 1.0)
    return float(np.sum(score))


def regression_metrics(y_true: np.ndarray,
                       y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    score = nasa_score(np.asarray(y_true), np.asarray(y_pred))
    return {"rmse": rmse, "mae": mae, "nasa_score": score}


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    metrics = {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def anomaly_metrics(
    alert_rul_values: np.ndarray,
    total_points: int,
    alert_count: int,
) -> dict[str, float]:
    if alert_count == 0:
        return {
            "alert_rate": 0.0,
            "mean_alert_rul": float("nan"),
            "median_alert_rul": float("nan"),
        }

    return {
        "alert_rate": float(alert_count / max(total_points, 1)),
        "mean_alert_rul": float(np.mean(alert_rul_values)),
        "median_alert_rul": float(np.median(alert_rul_values)),
    }
