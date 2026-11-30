"""SAC policy and baseline evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ObservationNormalizer,
    TrackerConfig,
    circular_azimuth_delta_deg,
    circular_azimuth_movement_deg,
    wrap_azimuth_deg,
)
from .data import daily_episodes
from .environment import (
    SolarTrackingEnv,
    calculate_poa_components,
    calculate_pv_output,
)


def evaluate_sac(
    model: Any,
    environment: SolarTrackingEnv,
) -> pd.DataFrame:
    """Run a deterministic policy once over every evaluation day."""
    records: list[dict[str, Any]] = []
    for episode_index in range(len(environment.episodes)):
        observation, _ = environment.reset(
            options={"episode_index": episode_index}
        )
        terminated = False
        while not terminated:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, _, info = environment.step(action)
            records.append({"strategy": "SAC", **info})
    return pd.DataFrame.from_records(records)


def _baseline_record(
    strategy: str,
    row: pd.Series,
    panel_azimuth: float,
    panel_tilt: float,
    previous_azimuth: float,
    previous_tilt: float,
    normalizer: ObservationNormalizer,
    config: TrackerConfig,
) -> dict[str, Any]:
    poa = calculate_poa_components(row, panel_azimuth, panel_tilt, config)
    ambient_temperature = normalizer.value_or_median(
        "ambient_temperature", float(row["ambient_temperature"])
    )
    cell_temperature, dc_power = calculate_pv_output(
        poa["gti_w_m2"], ambient_temperature, config
    )
    azimuth_movement = circular_azimuth_movement_deg(
        panel_azimuth, previous_azimuth
    )
    tilt_movement = abs(panel_tilt - previous_tilt)
    return {
        "strategy": strategy,
        "timestamp": row["timestamp"].isoformat(),
        "date": str(row["date"]),
        "panel_azimuth_deg": panel_azimuth,
        "panel_tilt_deg": panel_tilt,
        "delta_azimuth_deg": circular_azimuth_delta_deg(
            panel_azimuth, previous_azimuth
        ),
        "delta_tilt_deg": panel_tilt - previous_tilt,
        "azimuth_movement_deg": azimuth_movement,
        "tilt_movement_deg": tilt_movement,
        "total_movement_deg": azimuth_movement + tilt_movement,
        **poa,
        "ambient_temperature_c": ambient_temperature,
        "cell_temperature_c": cell_temperature,
        "dc_power_w": dc_power,
        "raw_reward_gti": poa["gti_w_m2"],
    }


def evaluate_baselines(
    data: pd.DataFrame,
    normalizer: ObservationNormalizer,
    config: TrackerConfig,
) -> pd.DataFrame:
    """Evaluate fixed-horizontal and rule-based sun-tracking baselines."""
    records: list[dict[str, Any]] = []
    for indices in daily_episodes(data):
        # A fixed horizontal panel has no actuator movement during a day.
        fixed_azimuth = config.initial_azimuth
        for row_index in indices:
            row = data.iloc[int(row_index)]
            records.append(
                _baseline_record(
                    "Fixed horizontal",
                    row,
                    fixed_azimuth,
                    0.0,
                    fixed_azimuth,
                    0.0,
                    normalizer,
                    config,
                )
            )

        tracker_azimuth = config.initial_azimuth
        tracker_tilt = config.initial_tilt
        for row_index in indices:
            row = data.iloc[int(row_index)]
            previous_azimuth = tracker_azimuth
            previous_tilt = tracker_tilt
            target_azimuth = float(
                np.clip(
                    row["solar_azimuth"],
                    config.azimuth_min,
                    config.azimuth_max,
                )
            )
            target_tilt = float(
                np.clip(
                    90.0 - row["solar_altitude"],
                    config.tilt_min,
                    config.tilt_max,
                )
            )
            azimuth_delta = circular_azimuth_delta_deg(
                target_azimuth, previous_azimuth
            )
            tracker_azimuth = wrap_azimuth_deg(
                previous_azimuth
                + float(
                    np.clip(
                        azimuth_delta,
                        -config.max_azimuth_change,
                        config.max_azimuth_change,
                    )
                )
            )
            tracker_tilt = float(
                np.clip(
                    previous_tilt
                    + np.clip(
                        target_tilt - previous_tilt,
                        -config.max_tilt_change,
                        config.max_tilt_change,
                    ),
                    config.tilt_min,
                    config.tilt_max,
                )
            )
            records.append(
                _baseline_record(
                    "Rule-based tracking",
                    row,
                    tracker_azimuth,
                    tracker_tilt,
                    previous_azimuth,
                    previous_tilt,
                    normalizer,
                    config,
                )
            )
    return pd.DataFrame.from_records(records)


def summarize_evaluation(
    trajectories: pd.DataFrame, interval_minutes: int
) -> pd.DataFrame:
    """Calculate energy gain and actuator movement metrics by strategy."""
    rows: list[dict[str, Any]] = []
    for strategy, group in trajectories.groupby("strategy", sort=False):
        day_count = int(group["date"].nunique())
        total_movement = float(group["total_movement_deg"].sum())
        rows.append(
            {
                "strategy": strategy,
                "evaluation_days": day_count,
                "samples": len(group),
                "mean_gti_w_m2": float(group["gti_w_m2"].mean()),
                "total_dc_power_w": float(group["dc_power_w"].sum()),
                "mean_dc_power_w": float(group["dc_power_w"].mean()),
                "total_actuator_movement_deg": total_movement,
                "actuator_movement_deg_per_day": (
                    total_movement / day_count if day_count else np.nan
                ),
            }
        )

    summary = pd.DataFrame(rows)
    fixed_rows = summary.loc[summary["strategy"] == "Fixed horizontal"]
    if fixed_rows.empty:
        raise ValueError("Fixed-horizontal results are required for energy gain.")
    fixed_power = float(fixed_rows.iloc[0]["total_dc_power_w"])
    if fixed_power > 0:
        summary["energy_gain_vs_fixed_percent"] = (
            (summary["total_dc_power_w"] - fixed_power) / fixed_power * 100.0
        )
    else:
        summary["energy_gain_vs_fixed_percent"] = np.nan
    return summary
