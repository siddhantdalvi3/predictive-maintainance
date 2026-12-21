# Predictive Maintenance on NASA C-MAPSS

Estimates the Remaining Useful Life (RUL) of turbofan engines from their sensor readings, and flags engines that are close to failure. It uses NASA's C-MAPSS engine degradation data.

![Predicted vs true remaining life for four FD001 test engines](docs/rul_examples.png)

The four FD001 test engines with the longest records. True remaining life is capped at 130 cycles, because early in an engine's life there is no sign of wear to learn from.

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
| FD001 | 100 | 17.77 | 12.98 | 17.62 | 0.834 | 0.731 | 0.834 | 0.650 |
| FD002 | 259 | 18.72 | 13.98 | 17.36 | 0.840 | 0.758 | 0.722 | 0.797 |
| FD003 | 100 | 14.95 | 9.73 | 18.80 | 0.888 | 0.778 | 0.715 | 0.852 |
| FD004 | 248 | 16.86 | 11.02 | 19.49 | 0.725 | 0.654 | 0.576 | 0.757 |

## Key Takeaways

- RUL error is 15 to 19 cycles on every subset, including FD002 and FD004, which mix six operating conditions.
- Errors lean towards predicting failure too early, as engines 91 and 93 in the chart above show: of the misses larger than 15 cycles, 53-67% are early, depending on the subset. That is the safer error for maintenance planning.
- Sensor readings are scaled per operating condition with statistics learned on the training engines and saved with the model, so test and new data are scaled the same way. Earlier versions scaled the test set with its own statistics, which pushed RMSE to 34-43.
- The failure alert (failure within 30 cycles) has 65-85% precision at 58-83% recall. Moving the threshold trades missed failures against extra inspections.

## Full Pipeline Shortcut

Run train + evaluate + report generation for all subsets with one command:

```bash
uv run python scripts/evaluate_subsets.py --data-dir data/raw --subsets FD001 FD002 FD003 FD004 --models-root models --reports-dir reports/robustness && uv run python scripts/generate_reports.py --data-dir data/raw --robustness-dir reports/robustness --output-dir reports --subsets FD001 FD002 FD003 FD004
```

## ROI Framing

The ROI module estimates savings from proactive maintenance by comparing preventive policy costs against run-to-failure costs under assumptions for downtime cost and failure penalties.
