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

## Results (FD001-FD004)

Values below are from `reports/robustness/overall_metrics.csv`, scored on the official C-MAPSS test sets. RMSE and MAE are in cycles. "Last cycle" is the standard benchmark: one prediction per test engine, at its final recorded cycle.

| Subset | Engines | RMSE (all cycles) | MAE | RMSE (last cycle) | PR-AUC | F1 | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | 100 | 17.69 | 12.92 | 18.06 | 0.834 | 0.727 | 0.834 | 0.644 |
| FD002 | 259 | 18.74 | 14.00 | 17.35 | 0.839 | 0.758 | 0.726 | 0.792 |
| FD003 | 100 | 15.04 | 9.73 | 19.27 | 0.884 | 0.771 | 0.711 | 0.841 |
| FD004 | 248 | 16.90 | 11.04 | 19.32 | 0.723 | 0.657 | 0.578 | 0.762 |

## Key Takeaways

- RUL error is 15 to 19 cycles on every subset, including FD002 and FD004, which mix six operating conditions.
- Sensor readings are scaled per operating condition with statistics learned on the training engines and saved with the model, so test and new data are scaled the same way. Earlier versions scaled the test set with its own statistics, which pushed RMSE to 34-43.
- The failure alert (failure within 30 cycles) has 64-84% precision at 58-83% recall. Moving the threshold trades missed failures against extra inspections.

## Full Pipeline Shortcut

Run train + evaluate + report generation for all subsets with one command:

```bash
uv run python scripts/evaluate_subsets.py --data-dir data/raw --subsets FD001 FD002 FD003 FD004 --models-root models --reports-dir reports/robustness && uv run python scripts/generate_reports.py --data-dir data/raw --robustness-dir reports/robustness --output-dir reports --subsets FD001 FD002 FD003 FD004
```

## ROI Framing

The ROI module estimates savings from proactive maintenance by comparing preventive policy costs against run-to-failure costs under assumptions for downtime cost and failure penalties.
