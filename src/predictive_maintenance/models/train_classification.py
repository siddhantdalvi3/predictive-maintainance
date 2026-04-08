from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from predictive_maintenance.eval.metrics import classification_metrics
from predictive_maintenance.models.common import build_xy


@dataclass
class ClassificationTrainingResult:
    model_name: str
    model: Any
    metrics: dict[str, float]
    threshold: float


def _xgboost_classifier(random_state: int,
                        params: dict[str, Any] | None = None) -> Any:
    from xgboost import XGBClassifier

    base = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "eval_metric": "logloss",
        "random_state": random_state,
        "n_jobs": -1,
    }
    if params:
        base.update(params)
    return XGBClassifier(**base)


def train_failure_classifier_models(
    train_frame,
    val_frame,
    feature_cols: list[str],
    target_col: str = "fail_within_horizon",
    random_state: int = 42,
    use_xgboost: bool = True,
    xgb_params: dict[str, Any] | None = None,
    decision_threshold: float = 0.5,
) -> tuple[list[ClassificationTrainingResult], ClassificationTrainingResult]:
    """Train candidate classifiers and return all plus best by PR-AUC."""
    x_train, y_train = build_xy(train_frame, feature_cols, target_col)
    x_val, y_val = build_xy(val_frame, feature_cols, target_col)

    candidates: list[tuple[str, Any]] = [(
        "logistic_regression",
        LogisticRegression(max_iter=2000,
                           random_state=random_state,
                           class_weight="balanced"),
    )]

    if use_xgboost:
        xgb_model = _xgboost_classifier(random_state, xgb_params)
        calibrated = CalibratedClassifierCV(xgb_model, cv=3, method="sigmoid")
        candidates.append(("xgboost_classification_calibrated", calibrated))

    results: list[ClassificationTrainingResult] = []
    for model_name, model in candidates:
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_val)[:, 1]
        pred = (prob >= decision_threshold).astype("int64")
        metrics = classification_metrics(y_val.to_numpy(), pred, prob)
        results.append(
            ClassificationTrainingResult(
                model_name=model_name,
                model=model,
                metrics=metrics,
                threshold=decision_threshold,
            ))

    best = max(results, key=lambda item: item.metrics["pr_auc"])
    return results, best
