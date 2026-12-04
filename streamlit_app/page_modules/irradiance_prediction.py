"""Irradiance Prediction page (XGBoost / Random Forest / ANN)."""

from __future__ import annotations

from datetime import datetime, time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import empty_chart
from components.metrics import metric_card, section_header
from config import IRRADIANCE_MODELS, is_withoutARP
from utils.data import load_combined_data, filter_by_date
from utils.models import predict_irradiance_dni_dhi
from utils.pvlib_calc import calculate_solar_position_and_clearsky

USER_INPUT_FIELDS = [
    ("temperature", "Temperature (\u00b0C)", 30.0, -10.0, 60.0),
    ("relative_humidity", "Relative Humidity (%)", 70.0, 0.0, 100.0),
    ("clot", "Cloud Optical Thickness CLOT", 10.0, 0.0, 500.0),
    ("clth", "Cloud Top Height CLTH (km)", 5.0, 0.0, 20.0),
    ("cer_23", "Cloud Effective Radius CLER_23 (\u00b5m)", 15.0, 0.0, 100.0),
    ("cltype", "Cloud Type CLTYPE", 3.0, 0.0, 10.0),
]

if not is_withoutARP:
    USER_INPUT_FIELDS.append(("aot", "Aerosol Optical Thickness AOT", 0.25, 0.0, 2.0))

DATASET_COLUMN_MAP = {
    "temperature": "temp",
    "relative_humidity": "hum",
    "clot": "CLOT",
    "clth": "CLTH",
    "cer_23": "CLER_23",
    "cltype": "CLTYPE",
}

if not is_withoutARP:
    DATASET_COLUMN_MAP["aot"] = "AOT"


def _render_pvlib_results(pvlib_result: dict) -> None:
    pv_cols = st.columns(3)
    with pv_cols[0]:
        metric_card("Solar Azimuth (\u00b0)", f"{pvlib_result['solar_azimuth']:.2f}")
        metric_card("Solar Elevation (\u00b0)", f"{pvlib_result['solar_elevation']:.2f}")
    with pv_cols[1]:
        metric_card("Solar Zenith (\u00b0)", f"{pvlib_result['solar_zenith']:.2f}")
        metric_card("Clear Sky DNI (W/m\u00b2)", f"{pvlib_result['clearsky_dni']:.1f}")
    with pv_cols[2]:
        metric_card("Clear Sky DHI (W/m\u00b2)", f"{pvlib_result['clearsky_dhi']:.1f}")
        metric_card("Clear Sky GHI (W/m\u00b2)", f"{pvlib_result['clearsky_ghi']:.1f}")


def _render_user_inputs(user_values: dict, prefix: str, dataset_row=None) -> dict:
    cols = st.columns(3)
    for idx, (key, label, default, vmin, vmax) in enumerate(USER_INPUT_FIELDS):
        value = float(default)
        if dataset_row is not None:
            dataset_col = DATASET_COLUMN_MAP[key]
            if dataset_col in dataset_row:
                raw = dataset_row[dataset_col]
                if raw is not None and pd.notna(raw):
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        value = float(default)
        # Clamp dataset-sourced values to the valid input range so invalid
        # (e.g. negative or out-of-range) CLP measurements do not break the widget.
        value = float(min(max(value, vmin), vmax))
        widget_key = f"{prefix}_{key}"
        if dataset_row is not None:
            widget_key = f"{widget_key}_{dataset_row.name}"
        with cols[idx % 3]:
            user_values[key] = st.number_input(
                label,
                value=value,
                min_value=float(vmin),
                max_value=float(vmax),
                step=0.1,
                format="%.2f",
                key=widget_key,
            )
    return user_values


def _render_prediction_results(
    model_choice: str,
    dt_value: datetime,
    pvlib_result: dict,
    user_values: dict,
) -> None:
    st.divider()
    st.subheader("4. Prediction Results")

    if st.button("Predict DNI and DHI", type="primary", use_container_width=True):
        try:
            predicted_dni, predicted_dhi = predict_irradiance_dni_dhi(
                model_name=model_choice,
                temperature=user_values["temperature"],
                relative_humidity=user_values["relative_humidity"],
                clot=user_values["clot"],
                clth=user_values["clth"],
                cer_23=user_values["cer_23"],
                cltype=user_values["cltype"],
                aot=user_values.get("aot", float("nan")),
                clearsky_dhi=pvlib_result["clearsky_dhi"],
                clearsky_dni=pvlib_result["clearsky_dni"],
                clearsky_ghi=pvlib_result["clearsky_ghi"],
                solar_zenith_angle=pvlib_result["solar_zenith"],
                solar_azimuth_angle=pvlib_result["solar_azimuth"],
            )

            st.markdown("### User Inputs")
            input_cols = st.columns(4)
            display_inputs = [
                ("DateTime", dt_value.strftime("%Y-%m-%d %H:%M")),
                ("Temperature (\u00b0C)", f"{user_values['temperature']:.2f}"),
                ("Relative Humidity (%)", f"{user_values['relative_humidity']:.2f}"),
                ("CLOT", f"{user_values['clot']:.2f}"),
                ("CLTH (km)", f"{user_values['clth']:.2f}"),
                ("CLER_23 (\u00b5m)", f"{user_values['cer_23']:.2f}"),
                ("CLTYPE", f"{user_values['cltype']:.2f}"),
            ]
            if not is_withoutARP:
                display_inputs.append(("AOT", f"{user_values['aot']:.2f}"))
            for idx, (label, value) in enumerate(display_inputs):
                with input_cols[idx % 4]:
                    metric_card(label, value)

            st.divider()

            st.markdown("### PVLib Calculated Results")
            pvlib_cols = st.columns(3)
            with pvlib_cols[0]:
                metric_card("Solar Azimuth (\u00b0)", f"{pvlib_result['solar_azimuth']:.2f}")
                metric_card("Solar Elevation (\u00b0)", f"{pvlib_result['solar_elevation']:.2f}")
            with pvlib_cols[1]:
                metric_card("Solar Zenith (\u00b0)", f"{pvlib_result['solar_zenith']:.2f}")
            with pvlib_cols[2]:
                metric_card("Clear Sky DNI (W/m\u00b2)", f"{pvlib_result['clearsky_dni']:.1f}")
                metric_card("Clear Sky DHI (W/m\u00b2)", f"{pvlib_result['clearsky_dhi']:.1f}")
                metric_card("Clear Sky GHI (W/m\u00b2)", f"{pvlib_result['clearsky_ghi']:.1f}")

            st.caption(
                "Clear-sky irradiance is the theoretical irradiance under cloud-free "
                "conditions (PVLib Ineichen model). It is distinct from the predicted "
                "irradiance below."
            )

            st.divider()

            st.markdown("### Model Predictions")
            pred_cols = st.columns(2)
            with pred_cols[0]:
                metric_card("Predicted DNI (W/m\u00b2)", f"{predicted_dni:.1f}")
            with pred_cols[1]:
                metric_card("Predicted DHI (W/m\u00b2)", f"{predicted_dhi:.1f}")
            st.caption(f"Model: {IRRADIANCE_MODELS[model_choice]}")

            st.divider()

            st.markdown("### Clear Sky vs Predicted Irradiance")
            chart_cols = st.columns(2)
            with chart_cols[0]:
                fig = go.Figure(
                    go.Bar(
                        x=["Clear Sky", "Predicted"],
                        y=[pvlib_result["clearsky_dni"], predicted_dni],
                        marker_color=["#1f77b4", "#ff7f0e"],
                        text=[
                            f"{pvlib_result['clearsky_dni']:.1f}",
                            f"{predicted_dni:.1f}",
                        ],
                        textposition="outside",
                    )
                )
                fig.update_layout(
                    title="DNI: Clear Sky vs Predicted",
                    xaxis_title="Source",
                    yaxis_title="DNI (W/m\u00b2)",
                    height=400,
                    template="plotly_white",
                    margin=dict(l=60, r=20, t=60, b=60),
                )
                st.plotly_chart(fig, use_container_width=True)

            with chart_cols[1]:
                fig = go.Figure(
                    go.Bar(
                        x=["Clear Sky", "Predicted"],
                        y=[pvlib_result["clearsky_dhi"], predicted_dhi],
                        marker_color=["#1f77b4", "#ff7f0e"],
                        text=[
                            f"{pvlib_result['clearsky_dhi']:.1f}",
                            f"{predicted_dhi:.1f}",
                        ],
                        textposition="outside",
                    )
                )
                fig.update_layout(
                    title="DHI: Clear Sky vs Predicted",
                    xaxis_title="Source",
                    yaxis_title="DHI (W/m\u00b2)",
                    height=400,
                    template="plotly_white",
                    margin=dict(l=60, r=20, t=60, b=60),
                )
                st.plotly_chart(fig, use_container_width=True)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def render(selected_key: str = None):
    section_header(
        "Irradiance Prediction",
        "Predict DNI and DHI using the trained XGBoost, Random Forest, or ANN models.",
    )

    st.info(
        "Solar position and clear-sky irradiance are calculated automatically from "
        "the DateTime using PVLib. Users do not enter solar position or clear-sky "
        "irradiance values directly."
    )

    model_choice = st.selectbox(
        "Prediction model",
        options=list(IRRADIANCE_MODELS.keys()),
        format_func=lambda k: IRRADIANCE_MODELS[k],
        index=0,
    )

    input_mode = st.radio(
        "Input mode",
        options=["Manual Input", "Dataset (by Date)"],
        horizontal=True,
        key="irr_input_mode",
    )

    pvlib_result = None
    dt_value = None
    user_values = {}

    if input_mode == "Manual Input":
        st.subheader("1. DateTime (source for PVLib calculations)")
        col_dt1, col_dt2 = st.columns(2)
        with col_dt1:
            selected_date = st.date_input("Date", key="irr_date")
        with col_dt2:
            selected_time = st.time_input(
                "Time", value=time(10, 0), key="irr_time"
            )

        if selected_date is None or selected_time is None:
            st.warning("Please select both a date and time.")
            return

        dt_value = datetime.combine(selected_date, selected_time)

        st.subheader("2. PVLib Calculated Results (backend, from DateTime)")
        try:
            pvlib_result = calculate_solar_position_and_clearsky(dt_value)
        except Exception as exc:
            st.error(f"PVLib calculation failed: {exc}")
            return

        _render_pvlib_results(pvlib_result)

        st.divider()
        st.subheader("3. User Inputs")
        st.caption("Clear-sky and solar position values above are calculated, not user-entered.")

        _render_user_inputs(user_values, "irr")
    else:
        st.subheader("1. Select Date from Dataset")
        try:
            combined_df = load_combined_data()
        except Exception as exc:
            st.error(f"Failed to load dataset: {exc}")
            return

        available_dates = sorted(combined_df["Datetime"].dt.date.unique())
        selected_date = st.selectbox(
            "Date",
            options=available_dates,
            key="irr_dataset_date",
        )

        if selected_date is None:
            st.warning("Please select a date.")
            return

        day_df = filter_by_date(combined_df, "Datetime", selected_date)

        # Exclude records that failed quality checks or were flagged as raining,
        # since their CLP readings may be invalid or negative.
        if "data_quality_pass" in day_df.columns:
            day_df = day_df[day_df["data_quality_pass"].astype(str).isin(["1", "True", "true"])]
        if "rain_detected" in day_df.columns:
            day_df = day_df[day_df["rain_detected"].astype(str).isin(["0", "False", "false"])]

        if day_df.empty:
            st.warning(f"No quality-approved records available for {selected_date}.")
            return

        st.info(f"Found {len(day_df)} record(s) for {selected_date}.")

        row_options = []
        for _, row in day_df.iterrows():
            ts = row["Datetime"]
            label = ts.strftime("%Y-%m-%d %H:%M:%S")
            row_options.append((label, row))

        selected_label = st.selectbox(
            "Select record (timestamp)",
            options=[label for label, _ in row_options],
            key="irr_dataset_row",
        )

        selected_row = next(row for label, row in row_options if label == selected_label)
        dt_value = selected_row["Datetime"]

        st.subheader("2. PVLib Calculated Results (from selected record DateTime)")
        try:
            pvlib_result = calculate_solar_position_and_clearsky(dt_value)
        except Exception as exc:
            st.error(f"PVLib calculation failed: {exc}")
            return

        _render_pvlib_results(pvlib_result)

        st.divider()
        st.subheader("3. User Inputs (from dataset record)")
        st.caption("Values below are loaded from the selected dataset record.")

        _render_user_inputs(user_values, "irr", dataset_row=selected_row)

    _render_prediction_results(model_choice, dt_value, pvlib_result, user_values)
