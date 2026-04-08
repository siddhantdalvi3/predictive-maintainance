from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _configure_src_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train predictive maintenance models")
    parser.add_argument("--data-dir",
                        default="data/raw",
                        help="Directory containing C-MAPSS files")
    parser.add_argument("--subset",
                        default="FD001",
                        help="C-MAPSS subset (FD001-FD004)")
    parser.add_argument("--output-dir",
                        default="models",
                        help="Directory to store model artifacts")
    parser.add_argument("--data-config",
                        default="config/data_config.yaml",
                        help="Data config path")
    parser.add_argument(
        "--model-config",
        default="config/model_config.yaml",
        help="Model config path",
    )
    return parser.parse_args()


def main() -> None:
    _configure_src_path()
    from predictive_maintenance.pipeline import run_training_pipeline

    args = parse_args()
    summary = run_training_pipeline(
        data_dir=args.data_dir,
        subset=args.subset,
        output_dir=args.output_dir,
        data_config_path=args.data_config,
        model_config_path=args.model_config,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
