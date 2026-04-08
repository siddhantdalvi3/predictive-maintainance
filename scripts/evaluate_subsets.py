from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def _configure_src_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=
        "Train and evaluate C-MAPSS subsets with robustness comparison")
    parser.add_argument("--data-dir",
                        default="data/raw",
                        help="Directory containing C-MAPSS files")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["FD001", "FD002", "FD003", "FD004"],
        help="Subset list to train and evaluate",
    )
    parser.add_argument(
        "--models-root",
        default="models",
        help="Root directory for per-subset model artifacts",
    )
    parser.add_argument(
        "--reports-dir",
        default="reports/robustness",
        help="Output directory for robustness comparison artifacts",
    )
    parser.add_argument("--data-config",
                        default="config/data_config.yaml",
                        help="Data config path")
    parser.add_argument("--model-config",
                        default="config/model_config.yaml",
                        help="Model config path")
    return parser.parse_args()


def main() -> None:
    _configure_src_path()
    from predictive_maintenance.evaluation import evaluate_subset_with_artifacts
    from predictive_maintenance.pipeline import run_training_pipeline

    args = parse_args()
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    overall_rows: list[dict[str, float | str]] = []
    regime_frames: list[pd.DataFrame] = []

    for subset in args.subsets:
        subset_lower = subset.lower()
        model_dir = Path(args.models_root) / subset_lower

        train_summary = run_training_pipeline(
            data_dir=args.data_dir,
            subset=subset,
            output_dir=model_dir,
            data_config_path=args.data_config,
            model_config_path=args.model_config,
        )

        eval_result = evaluate_subset_with_artifacts(
            data_dir=args.data_dir,
            subset=subset,
            artifacts_dir=model_dir,
            data_config_path=args.data_config,
        )

        row = {
            **eval_result.overall_metrics,
            "train_best_reg_model":
            train_summary["best_regression"]["model"],
            "train_best_cls_model":
            train_summary["best_classification"]["model"],
        }
        overall_rows.append(row)
        regime_frames.append(eval_result.regime_metrics)

        diagnostics_file = reports_dir / f"diagnostics_{subset}.csv"
        eval_result.diagnostics.to_csv(diagnostics_file, index=False)

    overall_df = pd.DataFrame(overall_rows).sort_values("subset")
    regime_df = pd.concat(regime_frames, ignore_index=True)

    overall_path = reports_dir / "overall_metrics.csv"
    regime_path = reports_dir / "regime_metrics.csv"
    summary_path = reports_dir / "robustness_summary.json"

    overall_df.to_csv(overall_path, index=False)
    regime_df.to_csv(regime_path, index=False)

    summary = {
        "subsets":
        args.subsets,
        "overall_metrics_csv":
        str(overall_path),
        "regime_metrics_csv":
        str(regime_path),
        "diagnostics_files": [
            str(reports_dir / f"diagnostics_{subset}.csv")
            for subset in args.subsets
        ],
        "best_rmse_subset":
        overall_df.sort_values("reg_rmse").iloc[0]["subset"],
        "best_pr_auc_subset":
        overall_df.sort_values("cls_pr_auc",
                               ascending=False).iloc[0]["subset"],
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
