from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _configure_src_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the report charts"
    )
    parser.add_argument("--data-dir",
                        default="data/raw",
                        help="C-MAPSS raw data directory")
    parser.add_argument(
        "--robustness-dir",
        default="reports/robustness",
        help="Directory with robustness outputs from evaluate_subsets.py",
    )
    parser.add_argument("--output-dir",
                        default="reports",
                        help="Directory for generated plots")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["FD001", "FD002", "FD003", "FD004"],
        help="Subset list to include in visuals",
    )
    return parser.parse_args()


def _sensor_drift_plot(data_dir: Path, subsets: list[str],
                       output_dir: Path) -> Path:
    from predictive_maintenance.data.ingest import SENSOR_COLS, load_cmapss_split

    selected_sensors = [SENSOR_COLS[1], SENSOR_COLS[6], SENSOR_COLS[10]]
    fig, axes = plt.subplots(1,
                             len(selected_sensors),
                             figsize=(17, 5),
                             constrained_layout=True)

    for axis, sensor in zip(axes, selected_sensors, strict=False):
        for subset in subsets:
            train = load_cmapss_split(data_dir=data_dir,
                                      subset=subset,
                                      split="train")
            by_cycle = train.groupby("cycle")[sensor].mean().reset_index()
            baseline = by_cycle[sensor].iloc[0]
            by_cycle["drift"] = by_cycle[sensor] - baseline
            axis.plot(by_cycle["cycle"],
                      by_cycle["drift"],
                      label=subset,
                      linewidth=1.8)

        axis.set_title(f"Sensor Drift: {sensor}")
        axis.set_xlabel("Cycle")
        axis.set_ylabel("Mean Drift vs Cycle 1")
        axis.grid(alpha=0.25)

    axes[0].legend(title="Subset")
    out_path = output_dir / "sensor_drift.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _error_distribution_plot(robustness_dir: Path, subsets: list[str],
                             output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    for subset in subsets:
        diag_path = robustness_dir / f"diagnostics_{subset}.csv"
        diagnostics = pd.read_csv(diag_path)
        errors = diagnostics["rul_error"].to_numpy()
        ax.hist(errors, bins=70, alpha=0.35, density=True, label=subset)

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("RUL Prediction Error Distribution")
    ax.set_xlabel("Prediction Error (Predicted RUL - True RUL)")
    ax.set_ylabel("Density")
    ax.legend(title="Subset")
    ax.grid(alpha=0.25)

    out_path = output_dir / "error_distribution.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _alert_lead_time_plot(robustness_dir: Path, subsets: list[str],
                          output_dir: Path) -> Path:
    rows: list[dict[str, float | str]] = []

    for subset in subsets:
        diag_path = robustness_dir / f"diagnostics_{subset}.csv"
        diagnostics = pd.read_csv(diag_path)

        for _unit_id, unit_df in diagnostics.groupby("unit_id"):
            unit_df = unit_df.sort_values("cycle")

            cls_alerts = unit_df[unit_df["failure_risk_alert"] == 1]
            if not cls_alerts.empty:
                rows.append({
                    "subset": subset,
                    "model": "classification",
                    "lead_time_rul": float(cls_alerts.iloc[0]["rul"]),
                })

            ano_alerts = unit_df[unit_df["anomaly_alert"] == 1]
            if not ano_alerts.empty:
                rows.append({
                    "subset": subset,
                    "model": "anomaly",
                    "lead_time_rul": float(ano_alerts.iloc[0]["rul"]),
                })

    lead_df = pd.DataFrame(rows)
    lead_df.to_csv(output_dir / "alert_lead_time.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    positions = []
    labels = []
    box_data = []
    pos = 1

    for subset in subsets:
        for model in ["classification", "anomaly"]:
            values = lead_df.loc[
                (lead_df["subset"] == subset) & (lead_df["model"] == model),
                "lead_time_rul",
            ].dropna().to_numpy()
            if len(values) == 0:
                continue
            positions.append(pos)
            labels.append(f"{subset}\n{model}")
            box_data.append(values)
            pos += 1

    ax.boxplot(box_data, positions=positions, widths=0.6, patch_artist=True)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_title("Alert Lead-Time (RUL at First Alert)")
    ax.set_ylabel("Lead-Time in Cycles (Higher is Earlier Warning)")
    ax.grid(alpha=0.25, axis="y")

    out_path = output_dir / "alert_lead_time.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _regime_robustness_heatmap(robustness_dir: Path, output_dir: Path) -> Path:
    regime_path = robustness_dir / "regime_metrics.csv"
    regime_df = pd.read_csv(regime_path)

    pivot = regime_df.pivot_table(
        index="operating_regime",
        columns="subset",
        values="reg_rmse",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(9, max(4, 0.8 * len(pivot))),
                           constrained_layout=True)
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))
    ax.set_title("Operating Regime Robustness (RMSE)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("RMSE")

    out_path = output_dir / "regime_robustness_rmse.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _write_report_index(output_dir: Path, generated: dict[str, Path]) -> Path:
    lines = [
        "# Predictive Maintenance Report Visuals",
        "",
        "Charts generated by scripts/generate_reports.py:",
        "",
    ]
    for name, path in generated.items():
        lines.append(f"- {name}: {path.as_posix()}")

    index_path = output_dir / "report_index.md"
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index_path


def main() -> None:
    _configure_src_path()
    args = parse_args()

    data_dir = Path(args.data_dir)
    robustness_dir = Path(args.robustness_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated: dict[str, Path] = {}
    generated["Sensor Drift"] = _sensor_drift_plot(data_dir, args.subsets,
                                                   output_dir)
    generated["Error Distribution"] = _error_distribution_plot(
        robustness_dir,
        args.subsets,
        output_dir,
    )
    generated["Alert Lead-Time"] = _alert_lead_time_plot(
        robustness_dir,
        args.subsets,
        output_dir,
    )
    generated["Regime Robustness Heatmap"] = _regime_robustness_heatmap(
        robustness_dir,
        output_dir,
    )
    generated["Index"] = _write_report_index(output_dir, generated)

    for name, path in generated.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
