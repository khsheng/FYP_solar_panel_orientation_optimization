"""Visualize SAC tracker evaluation results.

Aggregates data into the time-of-day dimension (10:00, 10:10, ... 16:00),
averaging across all dates. X-axis labels like "10.00", "10.10", etc.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("result_visuatlization")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAJECTORIES_PATH = Path("model_training/models/sac_tracker/evaluation_trajectories.csv")

START_TIME = "10:00"
END_TIME = "16:00"


def save_fig(fig, name: str) -> None:
    fig.savefig(RESULTS_DIR / name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}")


def time_label(t) -> str:
    """Format a time as HH.MM (e.g. 10.00, 10.10)."""
    return f"{t.hour:02d}.{t.minute:02d}"


def filter_and_aggregate_by_time(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Filter to 10:00-16:00 and aggregate by time-of-day across all dates."""
    trajectories = trajectories.copy()
    trajectories["timestamp"] = pd.to_datetime(trajectories["timestamp"])
    trajectories["time"] = trajectories["timestamp"].dt.time

    start = pd.to_datetime(START_TIME).time()
    end = pd.to_datetime(END_TIME).time()
    mask = (trajectories["time"] >= start) & (trajectories["time"] <= end)
    filtered = trajectories.loc[mask].copy()

    if filtered.empty:
        raise ValueError("No data remains after filtering to 10:00-16:00.")

    # Aggregate to per-time-step means across all dates, per strategy
    agg = (
        filtered.groupby(["time", "strategy"], as_index=False)
        .agg(
            gti_w_m2=("gti_w_m2", "mean"),
            dc_power_w=("dc_power_w", "mean"),
            panel_azimuth_deg=("panel_azimuth_deg", "mean"),
            panel_tilt_deg=("panel_tilt_deg", "mean"),
            total_movement_deg=("total_movement_deg", "mean"),
        )
    )
    agg["time_label"] = agg["time"].apply(time_label)
    return filtered, agg


def compute_strategy_metrics(agg: pd.DataFrame) -> pd.DataFrame:
    """Compute per-strategy summary metrics from time-aggregated data."""
    strategies = agg["strategy"].unique().tolist()
    rows = []
    for strategy in strategies:
        sub = agg[agg["strategy"] == strategy]
        rows.append(
            {
                "strategy": strategy,
                "mean_gti_w_m2": float(sub["gti_w_m2"].mean()),
                "total_dc_power_w": float(sub["dc_power_w"].sum()),
                "mean_dc_power_w": float(sub["dc_power_w"].mean()),
                "total_actuator_movement_deg": float(sub["total_movement_deg"].sum()),
                "actuator_movement_deg_per_day": float(sub["total_movement_deg"].mean()),
            }
        )
    metrics = pd.DataFrame(rows)

    fixed = metrics.loc[metrics["strategy"] == "Fixed horizontal"]
    if not fixed.empty:
        fixed_power = float(fixed.iloc[0]["total_dc_power_w"])
        if fixed_power > 0:
            metrics["energy_gain_vs_fixed_percent"] = (
                (metrics["total_dc_power_w"] - fixed_power) / fixed_power * 100.0
            )
        else:
            metrics["energy_gain_vs_fixed_percent"] = np.nan
    else:
        metrics["energy_gain_vs_fixed_percent"] = np.nan
    return metrics


def main() -> None:
    if not TRAJECTORIES_PATH.is_file():
        print(f"Trajectories file not found: {TRAJECTORIES_PATH}")
        print("Run SAC training/evaluation first to generate results.")
        return

    trajectories = pd.read_csv(TRAJECTORIES_PATH)
    print(f"Loaded trajectories: {len(trajectories)} rows")

    filtered, agg = filter_and_aggregate_by_time(trajectories)
    print(f"After 10:00-16:00 filter + time aggregation: {len(agg)} rows")

    metrics = compute_strategy_metrics(agg)
    print("\nComputed metrics:")
    print(metrics.to_string(index=False))

    strategies = metrics["strategy"].tolist()
    colors = {"SAC": "#1f77b4", "Fixed horizontal": "#d62728", "Rule-based tracking": "#2ca02c"}
    bar_colors = [colors.get(s, "#7f7f7f") for s in strategies]

    # Sort time labels chronologically
    time_labels = sorted(agg["time_label"].unique())

    # ========================================================================
    # 1. Energy Gain vs Fixed Horizontal (bar chart)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(strategies, metrics["energy_gain_vs_fixed_percent"], color=bar_colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Energy Gain vs Fixed Horizontal (%)")
    ax.set_title("Energy Gain Comparison vs Fixed Horizontal Panel (10:00-16:00, by time)")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=9,
        )
    fig.tight_layout()
    save_fig(fig, "energy_gain_comparison.png")

    # ========================================================================
    # 2. Total DC Power (bar chart)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(strategies, metrics["total_dc_power_w"], color=bar_colors)
    ax.set_ylabel("Total DC Power (W, summed over time steps)")
    ax.set_title("Total DC Power by Strategy (10:00-16:00)")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    save_fig(fig, "total_dc_power.png")

    # ========================================================================
    # 3. Mean GTI (bar chart)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(strategies, metrics["mean_gti_w_m2"], color=bar_colors)
    ax.set_ylabel("Mean GTI (W/m^2)")
    ax.set_title("Mean Global Tilted Irradiance by Strategy (10:00-16:00)")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    save_fig(fig, "mean_gti.png")

    # ========================================================================
    # 4. Actuator Movement (bar chart)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(strategies, metrics["total_actuator_movement_deg"], color=bar_colors)
    ax.set_ylabel("Total Actuator Movement (deg)")
    ax.set_title("Total Actuator Movement by Strategy (10:00-16:00)")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:,.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    save_fig(fig, "actuator_movement.png")

    # ========================================================================
    # 5. Actuator Movement per Day (bar chart)
    # ========================================================================
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(strategies, metrics["actuator_movement_deg_per_day"], color=bar_colors)
    ax.set_ylabel("Actuator Movement (deg/time-step)")
    ax.set_title("Actuator Movement per Time Step by Strategy (10:00-16:00)")
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    save_fig(fig, "actuator_movement_per_day.png")

    # ========================================================================
    # 6. Combined multi-metric comparison (normalized)
    # ========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    metric_names = [
        ("total_dc_power_w", "Total DC Power (W)", axes[0, 0]),
        ("mean_gti_w_m2", "Mean GTI (W/m^2)", axes[0, 1]),
        ("total_actuator_movement_deg", "Total Movement (deg)", axes[1, 0]),
        ("actuator_movement_deg_per_day", "Movement (deg/step)", axes[1, 1]),
    ]
    for col, title, ax in metric_names:
        values = metrics[col].values
        max_val = max(values) if max(values) > 0 else 1
        normalized = values / max_val * 100
        bars = ax.bar(strategies, normalized, color=bar_colors)
        ax.set_ylabel(f"{title} (normalized %)")
        ax.set_title(title)
        ax.set_ylim(0, 110)
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.annotate(
                f"{val:,.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("SAC Tracker: Multi-Metric Strategy Comparison (10:00-16:00)", y=1.02)
    fig.tight_layout()
    save_fig(fig, "multi_metric_comparison.png")

    # ========================================================================
    # 7. Time series by time-of-day (10.00, 10.10, ...)
    # ========================================================================
    # GTI by time of day
    fig, ax = plt.subplots(figsize=(14, 5))
    for strategy in strategies:
        sub = agg[agg["strategy"] == strategy].set_index("time_label").loc[time_labels]
        ax.plot(
            time_labels,
            sub["gti_w_m2"],
            label=strategy,
            marker="o",
            linewidth=1.5,
        )
    ax.set_ylabel("Mean GTI (W/m^2)")
    ax.set_title("GTI by Time of Day (10:00-16:00, averaged across dates)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, "gti_by_time.png")

    # DC Power by time of day
    fig, ax = plt.subplots(figsize=(14, 5))
    for strategy in strategies:
        sub = agg[agg["strategy"] == strategy].set_index("time_label").loc[time_labels]
        ax.plot(
            time_labels,
            sub["dc_power_w"],
            label=strategy,
            marker="o",
            linewidth=1.5,
        )
    ax.set_ylabel("Mean DC Power (W)")
    ax.set_title("DC Power by Time of Day (10:00-16:00, averaged across dates)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, "dc_power_by_time.png")

    # Panel azimuth by time of day
    fig, ax = plt.subplots(figsize=(14, 5))
    for strategy in strategies:
        sub = agg[agg["strategy"] == strategy].set_index("time_label").loc[time_labels]
        ax.plot(
            time_labels,
            sub["panel_azimuth_deg"],
            label=strategy,
            marker="o",
            linewidth=1.5,
        )
    ax.set_ylabel("Panel Azimuth (deg)")
    ax.set_title("Panel Azimuth by Time of Day (10:00-16:00)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, "azimuth_by_time.png")

    # Panel tilt by time of day
    fig, ax = plt.subplots(figsize=(14, 5))
    for strategy in strategies:
        sub = agg[agg["strategy"] == strategy].set_index("time_label").loc[time_labels]
        ax.plot(
            time_labels,
            sub["panel_tilt_deg"],
            label=strategy,
            marker="o",
            linewidth=1.5,
        )
    ax.set_ylabel("Panel Tilt (deg)")
    ax.set_title("Panel Tilt by Time of Day (10:00-16:00)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, "tilt_by_time.png")

    # Actuator movement by time of day
    fig, ax = plt.subplots(figsize=(14, 5))
    for strategy in strategies:
        sub = agg[agg["strategy"] == strategy].set_index("time_label").loc[time_labels]
        ax.plot(
            time_labels,
            sub["total_movement_deg"],
            label=strategy,
            marker="o",
            linewidth=1.5,
        )
    ax.set_ylabel("Movement (deg)")
    ax.set_title("Actuator Movement by Time of Day (10:00-16:00)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, "movement_by_time.png")

    print(f"\nAll visualizations saved to: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
