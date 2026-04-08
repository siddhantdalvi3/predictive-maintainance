from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class RoiConfig:
    preventive_cost: float
    failure_cost: float
    downtime_cost_per_hour: float
    preventive_downtime_hours: float
    failure_downtime_hours: float
    action_rul_threshold: float


def estimate_policy_roi(
    frame: pd.DataFrame,
    config: RoiConfig,
    unit_col: str = "unit_id",
    true_rul_col: str = "rul",
    pred_rul_col: str = "pred_rul",
) -> dict[str, float]:
    """Estimate ROI for threshold-triggered preventive maintenance."""
    expected_cols = {unit_col, true_rul_col, pred_rul_col}
    missing = expected_cols - set(frame.columns)
    if missing:
        raise ValueError(
            f"ROI frame is missing required columns: {sorted(missing)}")

    baseline_cost_per_unit = config.failure_cost + (
        config.failure_downtime_hours * config.downtime_cost_per_hour)
    proactive_cost_per_unit = config.preventive_cost + (
        config.preventive_downtime_hours * config.downtime_cost_per_hour)

    total_units = int(frame[unit_col].nunique())
    baseline_total_cost = baseline_cost_per_unit * total_units

    policy_total_cost = 0.0
    preventive_actions = 0
    failures = 0

    for _, unit_frame in frame.groupby(unit_col):
        unit_frame = unit_frame.sort_values("cycle")
        action_mask = unit_frame[pred_rul_col] <= config.action_rul_threshold
        acted = bool(action_mask.any())

        if acted:
            policy_total_cost += proactive_cost_per_unit
            preventive_actions += 1
        else:
            policy_total_cost += baseline_cost_per_unit
            failures += 1

    savings = baseline_total_cost - policy_total_cost
    savings_pct = (savings /
                   baseline_total_cost) * 100.0 if baseline_total_cost else 0.0

    return {
        "units": float(total_units),
        "baseline_total_cost": float(baseline_total_cost),
        "policy_total_cost": float(policy_total_cost),
        "absolute_savings": float(savings),
        "savings_percent": float(savings_pct),
        "preventive_actions": float(preventive_actions),
        "missed_failures": float(failures),
    }
