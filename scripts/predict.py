from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd


def _configure_src_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _load_artifact(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path}")
    return joblib.load(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict RUL, risk, and anomaly alerts")
    parser.add_argument("--input-csv",
                        required=True,
                        help="Input CSV with sensor timeline rows")
    parser.add_argument(
        "--artifacts-dir",
        default="models",
        help="Directory with trained model artifacts",
    )
    parser.add_argument("--output-csv",
                        default="reports/predictions.csv",
                        help="Output CSV path")
    return parser.parse_args()


def main() -> None:
    _configure_src_path()
    from predictive_maintenance.data.ingest import OP_SETTING_COLS, SENSOR_COLS
    from predictive_maintenance.data.transforms import add_operating_regime, normalize_by_regime
    from predictive_maintenance.features.timeseries import build_time_series_features

    args = parse_args()
    input_frame = pd.read_csv(args.input_csv)

    required_cols = {"unit_id", "cycle", *OP_SETTING_COLS, *SENSOR_COLS}
    missing = required_cols - set(input_frame.columns)
    if missing:
        raise ValueError(
            f"Input CSV missing required columns: {sorted(missing)}")

    artifacts_dir = Path(args.artifacts_dir)
    reg_artifact = _load_artifact(artifacts_dir /
                                  "rul_regression_model.joblib")
    norm_stats = reg_artifact.get("metadata", {}).get("normalization")

    transformed = add_operating_regime(input_frame, OP_SETTING_COLS)
    transformed = normalize_by_regime(transformed, SENSOR_COLS, stats=norm_stats)
    featured = build_time_series_features(transformed, sensor_cols=SENSOR_COLS)

    cls_artifact = _load_artifact(artifacts_dir /
                                  "failure_classification_model.joblib")
    anomaly_artifact = _load_artifact(artifacts_dir /
                                      "anomaly_baseline_model.joblib")

    feature_cols = reg_artifact["feature_cols"]
    x_data = featured[feature_cols]

    output = featured[["unit_id", "cycle"]].copy()
    output["pred_rul"] = reg_artifact["model"].predict(x_data)

    cls_prob = cls_artifact["model"].predict_proba(x_data)[:, 1]
    cls_threshold = float(
        cls_artifact.get("metadata", {}).get("threshold", 0.5))
    output["failure_risk_prob"] = cls_prob
    output["failure_risk_alert"] = (cls_prob >= cls_threshold).astype("int64")

    anomaly_scores = -anomaly_artifact["model"].decision_function(x_data)
    anomaly_threshold = float(
        anomaly_artifact.get("metadata", {}).get("threshold", 0.0))
    output["anomaly_score"] = anomaly_scores
    output["anomaly_alert"] = (anomaly_scores
                               >= anomaly_threshold).astype("int64")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    summary = {
        "rows": int(len(output)),
        "units": int(output["unit_id"].nunique()),
        "output_csv": str(output_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
