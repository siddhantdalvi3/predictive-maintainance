from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from predictive_maintenance.eval.metrics import regression_metrics
from predictive_maintenance.models.common import build_xy


@dataclass
class RegressionTrainingResult:
    model_name: str
    model: Any
    metrics: dict[str, float]
    predictions: list[float]


def _xgboost_regressor(random_state: int,
                       params: dict[str, Any] | None = None) -> Any:
    from xgboost import XGBRegressor

    base = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "reg:squarederror",
        "random_state": random_state,
        "n_jobs": -1,
    }
    if params:
        base.update(params)
    return XGBRegressor(**base)


def train_rul_regression_models(
    train_frame,
    val_frame,
    feature_cols: list[str],
    target_col: str = "rul",
    random_state: int = 42,
    use_xgboost: bool = True,
    xgb_params: dict[str, Any] | None = None,
) -> tuple[list[RegressionTrainingResult], RegressionTrainingResult]:
    """Train multiple RUL regressors and return all results + the best by RMSE."""
    x_train, y_train = build_xy(train_frame, feature_cols, target_col)
    x_val, y_val = build_xy(val_frame, feature_cols, target_col)

    candidates: list[tuple[str, Any]] = [
        ("linear_regression", LinearRegression()),
        (
            "random_forest_regression",
            RandomForestRegressor(n_estimators=300,
                                  random_state=random_state,
                                  n_jobs=-1),
        ),
    ]

    if use_xgboost:
        candidates.append(
            ("xgboost_regression", _xgboost_regressor(random_state,
                                                      xgb_params)))

    results: list[RegressionTrainingResult] = []
    for model_name, model in candidates:
        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        metrics = regression_metrics(y_val.to_numpy(), predictions)
        results.append(
            RegressionTrainingResult(
                model_name=model_name,
                model=model,
                metrics=metrics,
                predictions=predictions.tolist(),
            ))

    best = min(results, key=lambda item: item.metrics["rmse"])
    return results, best
