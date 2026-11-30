"""Dashboard page: key evaluation metrics and charts."""

from __future__ import annotations

from datetime import datetime, time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import empty_chart, multi_line_chart
from components.metrics import metric_card, metric_row, section_header
from config import PAGES
from utils.data import (
    load_evaluation_metrics,
    load_evaluation_trajectories,
    filter_by_date,
)

INTERVAL_MINUTES = 10


def _aggregate_by_time(trajectories: pd.DataFrame):
    df = trajectories.copy()
    df["time"] = df["timestamp"].dt.time
    agg = (
        df.groupby(["time", "strategy"], as_index=False)
        .agg(dc_power_w=("dc_power_w", "mean"), gti_w_m2=("gti_w_m2", "mean"))
    )
    return agg


def render(selected_key: str = None):
    section_header(
        "Dashboard",
        "Key results from the SAC evaluation (8 test days, 2026-07-15 to 2026-07-22)",
    )

    metrics = load_evaluation_metrics()
    trajectories = load_evaluation_trajectories()

    sac = metrics[metrics["strategy"] == "SAC"].iloc[0]
    fixed = metrics[metrics["strategy"] == "Fixed horizontal"].iloc[0]

    interval_hours = INTERVAL_MINUTES / 60.0
    sac_energy_wh = sac["total_dc_power_w"] * interval_hours

    metric_row(
        [
            {
                "label": "Total Energy Generated (Wh) - SAC",
                "value": f"{sac_energy_wh:,.0f}",
                "help": "Sum of DC power over all evaluation intervals (SAC strategy).",
            },
            {
                "label": "Energy Gain vs Fixed Horizontal (%)",
                "value": f"{sac['energy_gain_vs_fixed_percent']:.2f}%",
                "help": "SAC energy gain relative to the fixed-horizontal baseline.",
            },
            {
                "label": "Actuator Movement (deg)",
                "value": f"{sac['total_actuator_movement_deg']:,.1f}",
                "help": "Total actuator movement across all evaluation days (SAC).",
            },
            {
                "label": "Evaluation Days",
                "value": int(sac["evaluation_days"]),
                "help": "Number of distinct days in the SAC evaluation window.",
            },
        ],
        columns=4,
    )

    st.divider()

    section_header(
        "Selected Evaluation Date",
        "Filter the detail table and time-of-day charts by date.",
    )
    available_dates = sorted(trajectories["date"].unique())
    selected_date = st.selectbox(
        "Select date",
        options=available_dates,
        index=len(available_dates) - 1,
    )

    day_df = filter_by_date(trajectories, "timestamp", selected_date)

    if not day_df.empty:
        day_sac = day_df[day_df["strategy"] == "SAC"]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(
                "SAC Energy (Wh)",
                f"{day_sac['dc_power_w'].sum() * interval_hours:,.0f}",
            )
        with c2:
            st.metric(
                "SAC Actuator Movement (deg)",
                f"{day_sac['total_movement_deg'].sum():,.1f}",
            )
        with c3:
            st.metric("Samples", f"{len(day_sac)}")

    st.divider()

    section_header(
        "Energy Generation Comparison",
        "Total DC power by tracking strategy (summed over all evaluation intervals).",
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=metrics["strategy"].tolist(),
            y=metrics["total_dc_power_w"].tolist(),
            marker_color="#1f77b4",
            text=[f"{v:,.0f}" for v in metrics["total_dc_power_w"].tolist()],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Total DC Power by Strategy (W, summed)",
        xaxis_title="Tracking Strategy",
        yaxis_title="Total DC Power (W)",
        height=400,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
        uniformtext_minsize=8,
        uniformtext_mode="hide",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    section_header(
        "Energy Generation Throughout the Day",
        "Mean DC power by time-of-day, averaged across all evaluation dates.",
    )
    agg = _aggregate_by_time(trajectories)
    series = {}
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for i, strategy in enumerate(["SAC", "Rule-based tracking", "Fixed horizontal"]):
        sub = agg[agg["strategy"] == strategy].sort_values("time")
        series[strategy] = (sub["time"].tolist(), sub["dc_power_w"].tolist())

    fig = go.Figure()
    for i, (label, (x, y)) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                name=label,
                line=dict(color=colors[i % len(colors)], width=2),
                marker=dict(size=4),
            )
        )
    fig.update_layout(
        title="Mean DC Power by Time of Day",
        xaxis_title="Time of Day",
        yaxis_title="Mean DC Power (W)",
        height=400,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    section_header(
        f"Interval-Based Evaluation Results - {selected_date}",
        "Raw per-interval records for the selected date.",
    )
    if not day_df.empty:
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
        ]
        st.dataframe(
            day_df[display_cols].sort_values(["strategy", "timestamp"]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No data available for the selected date.")
