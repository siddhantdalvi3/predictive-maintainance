from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def build_xy(
    frame: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    x_frame = frame[feature_cols].copy()
    y_series = frame[target_col].copy()
    return x_frame, y_series


def save_model_artifact(
    output_dir: str | Path,
    artifact_name: str,
    model: Any,
    feature_cols: list[str],
    metrics: dict[str, float],
    metadata: dict[str, Any] | None = None,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "metadata": metadata or {},
    }

    artifact_file = output_path / f"{artifact_name}.joblib"
    joblib.dump(artifact, artifact_file)

    with (output_path / f"{artifact_name}.metrics.json").open(
            "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return artifact_file


def append_experiment_log(
    output_dir: str | Path,
    rows: list[dict[str, Any]],
    filename: str = "experiment_log.csv",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    log_path = output_path / filename

    new_frame = pd.DataFrame(rows)
    if log_path.exists():
        existing = pd.read_csv(log_path)
        merged = pd.concat([existing, new_frame], ignore_index=True)
    else:
        merged = new_frame

    merged.to_csv(log_path, index=False)
    return log_path
