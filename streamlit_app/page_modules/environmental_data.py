"""Environmental Data page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import multi_line_chart, empty_chart
from components.metrics import metric_row, section_header
from utils.data import load_combined_data, filter_by_date
from config import is_withoutARP


CLOUD_FEATURES = ["CLOT", "CLTH", "CLER_23", "CLTYPE"]
if not is_withoutARP:
    CLOUD_FEATURES.append("AOT")
IRRADIANCE_FEATURES = ["DNI clear", "DHI clear", "GHI clear"]
SOLAR_POSITION_FEATURES = ["Az sun", "Alt sun"]
SENSOR_FEATURES = ["temp", "hum", "voltage", "current", "power"]
LDR_FEATURES = ["ldr1", "ldr2", "ldr3", "ldr4"]

FEATURE_GROUPS = {
    "Himawari-8 (Cloud)": CLOUD_FEATURES,
    "NSRDB (Irradiance)": IRRADIANCE_FEATURES,
    "Solar Position": SOLAR_POSITION_FEATURES,
    "Local Sensors": SENSOR_FEATURES,
    "LDR Sensors": LDR_FEATURES,
}


def render(selected_key: str = None):
    section_header(
        "Environmental Data",
        "Environmental information from the combined Himawari-8, NSRDB, and local sensor datasets.",
    )

    df = load_combined_data()

    if df.empty:
        st.error("No environmental data available.")
        return

    section_header("Data Availability & Quality", "Overview of the loaded dataset.")
    total_rows = len(df)
    date_min = df["Datetime"].min()
    date_max = df["Datetime"].max()

    metric_row(
        [
            {"label": "Total Rows", "value": f"{total_rows:,}"},
            {
                "label": "Date Range Start",
                "value": str(date_min.date()) if pd.notna(date_min) else "N/A",
            },
            {
                "label": "Date Range End",
                "value": str(date_max.date()) if pd.notna(date_max) else "N/A",
            },
            {"label": "Columns", "value": f"{df.shape[1]}"},
        ],
        columns=4,
    )

    st.divider()

    section_header("Date Selection", "Select a date to view time-series charts.")
    available_dates = sorted(df["Datetime"].dt.date.unique())
    selected_date = st.selectbox(
        "Select date",
        options=available_dates,
        index=len(available_dates) - 2,
    )

    day_df = filter_by_date(df, "Datetime", selected_date)

    # Quality filter: exclude raining records and records with invalid
    # (negative) Himawari-8 cloud property values.
    day_df = day_df[~day_df["rain_detected"].astype(bool)]
    for col in ["CLOT", "CLTH", "CLER_23"]:
        if col in day_df.columns:
            day_df = day_df[pd.to_numeric(day_df[col], errors="coerce") >= 0]

    if day_df.empty:
        st.info("No quality-approved data available for the selected date.")
        return

    st.caption(f"Showing {len(day_df)} records for {selected_date}")

    st.subheader("Time-Series Charts")
    selected_groups = st.multiselect(
        "Select feature groups to display",
        options=list(FEATURE_GROUPS.keys()),
        default=["NSRDB (Irradiance)", "Solar Position", "Local Sensors"],
    )

    chart_series = {}
    colors = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
    ]
    color_idx = 0

    for group_name in selected_groups:
        for col in FEATURE_GROUPS[group_name]:
            if col not in day_df.columns:
                continue
            values = pd.to_numeric(day_df[col], errors="coerce")
            if values.notna().sum() == 0:
                continue
            chart_series[f"{group_name} - {col}"] = (
                day_df["Datetime"].tolist(),
                values.tolist(),
            )
            color_idx += 1

    if chart_series:
        fig = multi_line_chart(
            series=chart_series,
            title=f"Environmental Time-Series - {selected_date}",
            x_title="Time",
            y_title="Value",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.plotly_chart(
            empty_chart("No numeric data available for the selected groups."),
            use_container_width=True,
        )

    st.divider()

    section_header("Data Preview", f"First 50 rows for {selected_date}.")
    preview_columns = [
        column
        for column in day_df.columns
        if column
        not in (
            "valid_observations",
            "rain_detected_count",
            "data_quality_pass",
            "non_raining_percentage",
            "rain_detected",
        )
    ]
    st.dataframe(
        day_df[preview_columns].head(50),
        use_container_width=True,
        hide_index=True,
    )
