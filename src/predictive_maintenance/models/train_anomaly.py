from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest

from predictive_maintenance.eval.metrics import anomaly_metrics


@dataclass
class AnomalyTrainingResult:
    model_name: str
    model: IsolationForest
    metrics: dict[str, float]
    threshold: float


def train_anomaly_baseline(
    train_frame,
    val_frame,
    feature_cols: list[str],
    rul_col: str = "rul",
    healthy_rul_threshold: int = 80,
    contamination: float = 0.03,
    threshold_quantile: float = 0.98,
    random_state: int = 42,
) -> AnomalyTrainingResult:
    """Train IsolationForest on healthy windows and evaluate alert behavior."""
    healthy = train_frame[train_frame[rul_col] >= healthy_rul_threshold]
    if healthy.empty:
        healthy = train_frame

    model = IsolationForest(
        contamination=contamination,
        n_estimators=300,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(healthy[feature_cols])

    train_scores = -model.decision_function(train_frame[feature_cols])
    threshold = float(np.quantile(train_scores, threshold_quantile))

    val_scores = -model.decision_function(val_frame[feature_cols])
    alerts = val_scores >= threshold
    alert_rul = val_frame.loc[alerts, rul_col].to_numpy()

    metrics = anomaly_metrics(
        alert_rul_values=alert_rul,
        total_points=len(val_frame),
        alert_count=int(np.sum(alerts)),
    )

    return AnomalyTrainingResult(
        model_name="isolation_forest_anomaly",
        model=model,
        metrics=metrics,
        threshold=threshold,
    )
