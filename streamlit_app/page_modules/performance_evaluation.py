"""Performance Evaluation page.

Two independent sections, in order:

1. Irradiance Prediction Performance Evaluation - compares XGBoost, ANN,
   and Random Forest on DNI and DHI using a shared held-out test split.
2. Solar Panel Orientation Optimisation - preserves the existing SAC /
   rule-based / fixed-horizontal evaluation functionality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import grouped_bar_chart
from components.metrics import metric_card, metric_row, section_header
from utils.data import (
    filter_by_date,
    load_evaluation_metrics,
    load_evaluation_trajectories,
)
from utils.irradiance_evaluation import evaluate_all_irradiance_models

STRATEGIES = ["SAC", "Rule-based tracking", "Fixed horizontal"]
STRATEGY_LABELS = {
    "SAC": "SAC-based Tracking",
    "Rule-based tracking": "Rule-based Sun Tracking",
    "Fixed horizontal": "Fixed Horizontal",
}
INTERVAL_MINUTES = 10

# Display names for the irradiance models compared in Part 1.
IRRADIANCE_MODEL_LABELS = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "ann": "ANN",
}

# Colours used to distinguish DNI vs DHI in comparison charts.
TARGET_COLOURS = {"DNI": "#1f77b4", "DHI": "#ff7f0e"}


def _actuator_movement_summary(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Sum recorded panel movement over the aligned held-out trajectories."""
    movement_columns = (
        "delta_azimuth_deg",
        "delta_tilt_deg",
        "azimuth_movement_deg",
        "tilt_movement_deg",
        "total_movement_deg",
    )
    required_columns = {"strategy", "date", "timestamp", *movement_columns}
    missing_columns = required_columns - set(trajectories.columns)
    if missing_columns:
        raise ValueError(
            "Evaluation trajectories are missing actuator movement fields: "
            f"{sorted(missing_columns)}"
        )

    reference_schedule = None
    records = []
    for strategy in STRATEGIES:
        rows = trajectories.loc[trajectories["strategy"].eq(strategy)].sort_values(
            ["date", "timestamp"], kind="stable"
        )
        if rows.empty:
            raise ValueError(f"No held-out trajectory rows found for {strategy}.")
        if rows.duplicated(["date", "timestamp"]).any():
            raise ValueError(
                f"{strategy} has duplicate held-out timestamps."
            )

        schedule = list(
            rows.loc[:, ["date", "timestamp"]].itertuples(
                index=False, name=None
            )
        )
        if reference_schedule is None:
            reference_schedule = schedule
        elif schedule != reference_schedule:
            raise ValueError(
                "Strategies do not contain the same held-out timestamps and "
                "decision intervals."
            )

        movements = rows.loc[:, movement_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        movement_values = movements.to_numpy(dtype=np.float64)
        if not np.isfinite(movement_values).all():
            raise ValueError(
                f"{strategy} contains missing or non-finite movement values."
            )
        if (movement_values[:, 2:] < 0).any():
            raise ValueError(f"{strategy} contains negative movement values.")
        if not np.allclose(
            movements["azimuth_movement_deg"],
            movements["delta_azimuth_deg"].abs(),
        ):
            raise ValueError(
                f"{strategy} azimuth movement does not match its signed "
                "panel-angle deltas."
            )
        if not np.allclose(
            movements["tilt_movement_deg"],
            movements["delta_tilt_deg"].abs(),
        ):
            raise ValueError(
                f"{strategy} tilt movement does not match its signed "
                "panel-angle deltas."
            )
        if not np.allclose(
            movements["total_movement_deg"],
            movements["azimuth_movement_deg"]
            + movements["tilt_movement_deg"],
        ):
            raise ValueError(
                f"{strategy} total actuator movement does not equal azimuth "
                "plus tilt movement."
            )

        records.append(
            {
                "strategy": strategy,
                "azimuth_movement_deg": float(
                    movements["azimuth_movement_deg"].sum()
                ),
                "tilt_movement_deg": float(
                    movements["tilt_movement_deg"].sum()
                ),
                "total_movement_deg": float(
                    movements["total_movement_deg"].sum()
                ),
            }
        )

    summary = pd.DataFrame.from_records(records)
    fixed_movement = summary.loc[
        summary["strategy"].eq("Fixed horizontal"),
        [
            "azimuth_movement_deg",
            "tilt_movement_deg",
            "total_movement_deg",
        ],
    ]
    if not np.allclose(fixed_movement.to_numpy(dtype=np.float64), 0.0):
        raise ValueError("Fixed Horizontal must have zero actuator movement.")
    return summary


def _render_irradiance_evaluation() -> None:
    """Part 1: Irradiance Prediction Performance Evaluation.

    Compares XGBoost, ANN, and Random Forest on MAE, RMSE, and R² for DNI
    and DHI. All models are evaluated on the same held-out test split of the
    same dataset using the same targets and metrics. DNI and DHI are kept
    separate and never aggregated into a single value.
    """
    section_header(
        "Irradiance Prediction Performance Evaluation",
        "Comparison of XGBoost, Random Forest, and ANN on DNI and DHI using a "
        "shared held-out test split. Lower MAE/RMSE is better; higher R² is better.",
    )

    results = evaluate_all_irradiance_models()

    dataset = results.get("dataset")
    test_samples = results.get("test_samples")
    test_fraction = results.get("test_fraction")

    st.caption(
        f"Evaluation dataset: **{dataset}** | Held-out test split: last "
        f"{int(test_fraction * 100)}% of timestamps ({test_samples:,} samples) | "
        "Targets: DNI and DHI evaluated separately | Metrics: MAE (W/m²), "
        "RMSE (W/m²), R² (unitless)"
    )
    st.caption(
        "All models are loaded from their trained files and evaluated against "
        "ground-truth values in the shared test split. No illustrative or "
        "hardcoded results are displayed. Models that cannot be loaded are "
        "shown as unavailable rather than fabricated."
    )

    # Build per-target comparison rows and collect models with results
    # (for charts). DNI and DHI are kept separate; models are never combined
    # across targets.
    available_models = []  # models with both DNI and DHI results (for charts)
    for model_key in ("xgboost", "random_forest", "ann"):
        model_result = results.get(model_key) or {}
        label = IRRADIANCE_MODEL_LABELS[model_key]
        dni = model_result.get("DNI")
        dhi = model_result.get("DHI")
        has_both = dni is not None and dhi is not None
        if has_both:
            available_models.append((model_key, label, dni, dhi))

    any_result = any(
        (results.get(model_key) or {}).get(target) is not None
        for model_key in ("xgboost", "random_forest", "ann")
        for target in ("DNI", "DHI")
    )

    if not any_result:
        st.info(
            "No irradiance model evaluation results are available. Ensure the "
            "dataset and trained model files exist under "
            "model_training/irradiance_prediction/models/."
        )
        return

    st.subheader("Comparison Table - MAE, RMSE, and R² by Model and Target")
    st.caption(
        "DNI and DHI are evaluated separately. Lower MAE and RMSE indicate "
        "better performance; higher R² indicates better performance."
    )

    for target in ("DNI", "DHI"):
        target_rows = []
        for model_key in ("xgboost", "random_forest", "ann"):
            model_result = results.get(model_key) or {}
            label = IRRADIANCE_MODEL_LABELS[model_key]
            m = model_result.get(target)
            target_rows.append(
                {
                    "Model": label,
                    "MAE (W/m²)": f"{m['mae']:.3f}" if m is not None else "N/A",
                    "RMSE (W/m²)": (
                        f"{m['rmse']:.3f}" if m is not None else "N/A"
                    ),
                    "R²": f"{m['r2']:.3f}" if m is not None else "N/A",
                }
            )
        st.markdown(f"### {target}")
        st.dataframe(
            pd.DataFrame(target_rows),
            use_container_width=True,
            hide_index=True,
        )

    if available_models:
        model_names = [label for _, label, _, _ in available_models]
        for metric_key, metric_title, y_title in (
            ("mae", "MAE (W/m²)", "Mean Absolute Error (W/m²)"),
            ("rmse", "RMSE (W/m²)", "Root Mean Squared Error (W/m²)"),
            ("r2", "R² (unitless)", "Coefficient of Determination R²"),
        ):
            series = {
                "DNI": [dni[metric_key] for _, _, dni, _ in available_models],
                "DHI": [dhi[metric_key] for _, _, _, dhi in available_models],
            }
            fig = grouped_bar_chart(
                x=model_names,
                series=series,
                title=f"{metric_title} Comparison by Model and Target",
                x_title="Irradiance Model",
                y_title=y_title,
                height=420,
            )
            # Apply target-specific colours and value labels on top of bars.
            for trace, target in zip(fig.data, ("DNI", "DHI")):
                trace.marker.color = TARGET_COLOURS[target]
                trace.text = [f"{value:.3f}" for value in trace.y]
                trace.textposition = "outside"
            st.plotly_chart(fig, use_container_width=True)

    st.divider()


def render(selected_key: str = None):
    # Part 1: Irradiance Prediction Performance Evaluation (shown first).
    _render_irradiance_evaluation()

    # Part 2: Solar Panel Orientation Optimisation (existing functionality,
    # preserved unchanged and kept independent of Part 1).
    section_header(
        "Solar Panel Orientation Optimisation",
        "Comparison of SAC-based tracking, rule-based sun tracking, and fixed horizontal.",
    )

    metrics = load_evaluation_metrics()
    trajectories = load_evaluation_trajectories()

    if trajectories.empty:
        st.error("No evaluation data available.")
        return

    interval_hours = INTERVAL_MINUTES / 60.0

    st.subheader("Select Evaluation Date")
    available_dates = sorted(trajectories["date"].unique())
    selected_date = st.selectbox(
        "Date",
        options=available_dates,
        index=len(available_dates) - 1,
        key="perf_date",
    )

    day_df = filter_by_date(trajectories, "timestamp", selected_date)

    if day_df.empty:
        st.info("No evaluation data for the selected date.")
        return

    section_header(
        "Overall Evaluation Metrics (all 8 test days)", ""
    )

    metric_cards = []
    for strategy in STRATEGIES:
        row = metrics[metrics["strategy"] == strategy]
        if row.empty:
            continue
        r = row.iloc[0]
        energy_wh = r["total_dc_power_w"] * interval_hours
        metric_cards.append(
            {
                "label": f"{STRATEGY_LABELS[strategy]} - Energy (Wh)",
                "value": f"{energy_wh:,.0f}",
                "help": "Total DC energy over evaluation period.",
            }
        )
        metric_cards.append(
            {
                "label": f"{STRATEGY_LABELS[strategy]} - Energy Gain (%)",
                "value": f"{r['energy_gain_vs_fixed_percent']:.2f}%",
                "help": "Energy gain vs fixed horizontal.",
            }
        )
        metric_cards.append(
            {
                "label": f"{STRATEGY_LABELS[strategy]} - Movement (deg)",
                "value": f"{r['total_actuator_movement_deg']:,.1f}",
                "help": "Total actuator movement.",
            }
        )

    for i in range(0, len(metric_cards), 3):
        metric_row(metric_cards[i : i + 3], columns=3)

    st.divider()

    section_header(
        "Energy Generation Comparison",
        "Total DC power by strategy (Wh, all evaluation days).",
    )
    energy_by_strategy = {}
    for strategy in STRATEGIES:
        row = metrics[metrics["strategy"] == strategy]
        if not row.empty:
            energy_by_strategy[STRATEGY_LABELS[strategy]] = (
                row.iloc[0]["total_dc_power_w"] * interval_hours
            )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(energy_by_strategy.keys()),
            y=list(energy_by_strategy.values()),
            marker_color=["#1f77b4", "#2ca02c", "#d62728"],
            text=[f"{v:,.0f}" for v in energy_by_strategy.values()],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Total Energy Generated by Strategy (Wh)",
        xaxis_title="Tracking Strategy",
        yaxis_title="Energy (Wh)",
        height=400,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
        uniformtext_minsize=8,
        uniformtext_mode="hide",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    try:
        movement_summary = _actuator_movement_summary(trajectories)
    except ValueError as exc:
        st.error(f"Cannot compare actuator movement: {exc}")
    else:
        labels = [
            STRATEGY_LABELS[strategy]
            for strategy in movement_summary["strategy"]
        ]
        section_header(
            "Actuator Movement Comparison (All Held-Out Evaluation Data)",
            "Movement totals use the same evaluation timestamps and decision intervals for all strategies.",
        )
        st.caption(
            "Movement is summed from each strategy's consecutive panel-angle "
            "changes: azimuth uses circular angular distance, tilt uses "
            "absolute angular difference, and total actuator movement is "
            "azimuth plus tilt. Fixed Horizontal has zero panel movement."
        )

        movement_table = movement_summary.rename(
            columns={
                "strategy": "Strategy",
                "azimuth_movement_deg": "Total Azimuth Movement (\u00b0)",
                "tilt_movement_deg": "Total Tilt Movement (\u00b0)",
                "total_movement_deg": "Total Actuator Movement (\u00b0)",
            }
        )
        st.dataframe(
            movement_table,
            use_container_width=True,
            hide_index=True,
        )

        movement_cols = st.columns(2)
        with movement_cols[0]:
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Azimuth Movement",
                    x=labels,
                    y=movement_summary["azimuth_movement_deg"],
                    marker_color="#1f77b4",
                    text=[
                        f"{value:,.1f}"
                        for value in movement_summary["azimuth_movement_deg"]
                    ],
                    textposition="outside",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Tilt Movement",
                    x=labels,
                    y=movement_summary["tilt_movement_deg"],
                    marker_color="#ff7f0e",
                    text=[
                        f"{value:,.1f}"
                        for value in movement_summary["tilt_movement_deg"]
                    ],
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="Total Azimuth and Tilt Movement",
                xaxis_title="Tracking Strategy",
                yaxis_title="Movement (\u00b0)",
                barmode="group",
                height=420,
                template="plotly_white",
                margin=dict(l=60, r=20, t=60, b=80),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                ),
            )
            st.plotly_chart(fig, use_container_width=True)

        with movement_cols[1]:
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=movement_summary["total_movement_deg"],
                    marker_color=["#1f77b4", "#2ca02c", "#d62728"],
                    text=[
                        f"{value:,.1f}"
                        for value in movement_summary["total_movement_deg"]
                    ],
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="Total Actuator Movement",
                xaxis_title="Tracking Strategy",
                yaxis_title="Total Movement (\u00b0)",
                height=420,
                template="plotly_white",
                margin=dict(l=60, r=20, t=60, b=80),
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    section_header(
        "Tracking Angle Comparison (Time of Day)",
        "Mean panel azimuth and tilt by time-of-day, averaged across dates.",
    )
    day_agg = (
        day_df.groupby(["strategy", day_df["timestamp"].dt.time], as_index=False)
        .agg(
            panel_azimuth_deg=("panel_azimuth_deg", "mean"),
            panel_tilt_deg=("panel_tilt_deg", "mean"),
        )
    )

    az_series = {}
    tilt_series = {}
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for i, strategy in enumerate(STRATEGIES):
        sub = day_agg[day_agg["strategy"] == strategy].sort_values("timestamp")
        if sub.empty:
            continue
        az_series[STRATEGY_LABELS[strategy]] = (
            [str(t) for t in sub["timestamp"].tolist()],
            sub["panel_azimuth_deg"].tolist(),
        )
        tilt_series[STRATEGY_LABELS[strategy]] = (
            [str(t) for t in sub["timestamp"].tolist()],
            sub["panel_tilt_deg"].tolist(),
        )

    if az_series:
        col_az, col_tilt = st.columns(2)
        with col_az:
            fig = go.Figure()
            for j, (label, (x, y)) in enumerate(az_series.items()):
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines+markers",
                        name=label,
                        line=dict(color=colors[j % len(colors)], width=2),
                        marker=dict(size=4),
                    )
                )
            fig.update_layout(
                title="Panel Azimuth by Time of Day",
                xaxis_title="Time",
                yaxis_title="Azimuth (\u00b0)",
                height=400,
                template="plotly_white",
                margin=dict(l=60, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)
        with col_tilt:
            fig = go.Figure()
            for j, (label, (x, y)) in enumerate(tilt_series.items()):
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines+markers",
                        name=label,
                        line=dict(color=colors[j % len(colors)], width=2),
                        marker=dict(size=4),
                    )
                )
            fig.update_layout(
                title="Panel Tilt by Time of Day",
                xaxis_title="Time",
                yaxis_title="Tilt (\u00b0)",
                height=400,
                template="plotly_white",
                margin=dict(l=60, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    section_header(
        "Irradiance & Power by Time of Day (Selected Date)",
        "Mean GTI and DC power across strategies for the selected date.",
    )
    gti_series = {}
    power_series = {}
    for i, strategy in enumerate(STRATEGIES):
        sub_full = day_df[day_df["strategy"] == strategy].sort_values("timestamp")
        if sub_full.empty:
            continue
        gti_series[STRATEGY_LABELS[strategy]] = (
            [str(t) for t in sub_full["timestamp"].tolist()],
            sub_full["gti_w_m2"].tolist(),
        )
        power_series[STRATEGY_LABELS[strategy]] = (
            [str(t) for t in sub_full["timestamp"].tolist()],
            sub_full["dc_power_w"].tolist(),
        )

    if gti_series:
        col_gti, col_pwr = st.columns(2)
        with col_gti:
            fig = go.Figure()
            for j, (label, (x, y)) in enumerate(gti_series.items()):
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines+markers",
                        name=label,
                        line=dict(color=colors[j % len(colors)], width=2),
                        marker=dict(size=4),
                    )
                )
            fig.update_layout(
                title="GTI by Time of Day",
                xaxis_title="Time",
                yaxis_title="GTI (W/m\u00b2)",
                height=400,
                template="plotly_white",
                margin=dict(l=60, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)
        with col_pwr:
            fig = go.Figure()
            for j, (label, (x, y)) in enumerate(power_series.items()):
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines+markers",
                        name=label,
                        line=dict(color=colors[j % len(colors)], width=2),
                        marker=dict(size=4),
                    )
                )
            fig.update_layout(
                title="DC Power by Time of Day",
                xaxis_title="Time",
                yaxis_title="DC Power (W)",
                height=400,
                template="plotly_white",
                margin=dict(l=60, r=20, t=60, b=60),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    section_header(
        f"Interval-Based Evaluation Results - {selected_date}",
        "Raw per-interval records.",
    )
    display_cols = [
        "strategy",
        "timestamp",
        "panel_azimuth_deg",
        "panel_tilt_deg",
        "gti_w_m2",
        "dc_power_w",
        "azimuth_movement_deg",
        "tilt_movement_deg",
        "total_movement_deg",
        "ambient_temperature_c",
        "cell_temperature_c",
    ]
    available_cols = [c for c in display_cols if c in day_df.columns]
    st.dataframe(
        day_df[available_cols].sort_values(["strategy", "timestamp"]),
        use_container_width=True,
        hide_index=True,
    )
