# Predictive Maintenance on NASA C-MAPSS

Estimates the Remaining Useful Life (RUL) of turbofan engines from their sensor readings, and flags engines that are close to failure. It uses NASA's C-MAPSS engine degradation data.

## What it does

- Time-series feature engineering from multivariate sensor streams
- RUL regression for maintenance scheduling
- Failure-risk classification for alert workflows
- Unsupervised anomaly baseline for early warning
- ROI simulation translating model outputs to downtime and cost impact

## Tech Stack

- Python
- Pandas
- Scikit-learn
- XGBoost
- uv for dependency and command management

## Repository Layout

- src/predictive_maintenance: reusable project package
- scripts/train.py: end-to-end training orchestration
- scripts/predict.py: batch inference from sensor CSV
- config: data and model configuration
- tests: leakage, target, and smoke tests
- models: persisted model artifacts and experiment log

## Quick Start

1. Install dependencies

   uv sync

2. Run tests

   uv run pytest -q

3. Train all tracks (requires C-MAPSS files in data/raw)

   uv run python scripts/train.py --data-dir data/raw --subset FD001 --output-dir models

4. Run inference from a CSV

   uv run python scripts/predict.py --input-csv path/to/input.csv --artifacts-dir models --output-csv reports/predictions.csv

## Expected C-MAPSS Files

Place files in data/raw:

- train_FD001.txt
- test_FD001.txt
- RUL_FD001.txt

You can switch subset with --subset FD002, FD003, or FD004.

## Key Metrics

- Regression: RMSE, MAE, NASA score
- Classification: PR-AUC, F1, recall, precision, ROC-AUC
- Anomaly: alert rate, mean alert RUL, median alert RUL

## Results Table (FD001-FD004)

Values below are from `reports/robustness/overall_metrics.csv`.

| Subset | Units | RMSE | MAE | PR-AUC | F1 | Recall | Precision | Anomaly Alert Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | 100 | 43.24 | 36.97 | 0.810 | 0.210 | 1.000 | 0.118 | 0.0575 |
| FD002 | 259 | 34.07 | 26.70 | 0.783 | 0.442 | 0.981 | 0.285 | 0.0206 |
| FD003 | 100 | 39.32 | 31.09 | 0.765 | 0.310 | 1.000 | 0.183 | 0.0298 |
| FD004 | 248 | 37.43 | 28.26 | 0.616 | 0.352 | 0.992 | 0.214 | 0.0136 |

## Key Takeaways

- Best regression robustness by RMSE is on FD002 (34.07), indicating stronger fit on that operating profile.
- Best ranking quality for failure-risk classification is on FD001 (PR-AUC 0.810).
- Recall stays near 1.0 across subsets, which is favorable for safety-first maintenance alerting.
- Precision is lower than recall across all subsets, so this baseline still over-alerts and needs threshold tuning for production operations.
- Anomaly alert rate is small (1.36% to 5.75%), while mean anomaly lead-time is still meaningful (about 25 to 46 cycles).

## Full Pipeline Shortcut

Run train + evaluate + report generation for all subsets with one command:

```bash
uv run python scripts/evaluate_subsets.py --data-dir data/raw --subsets FD001 FD002 FD003 FD004 --models-root models --reports-dir reports/robustness && uv run python scripts/generate_reports.py --data-dir data/raw --robustness-dir reports/robustness --output-dir reports --subsets FD001 FD002 FD003 FD004
```

## ROI Framing

The ROI module estimates savings from proactive maintenance by comparing preventive policy costs against run-to-failure costs under assumptions for downtime cost and failure penalties.
