"""Solar Panel Orientation Optimisation page (SAC)."""

from __future__ import annotations

from datetime import datetime, time

import numpy as np
import pandas as pd
import streamlit as st

from components.charts import empty_chart
from components.metrics import metric_card, section_header
from config import (
    AZIMUTH_MAX,
    AZIMUTH_MIN,
    DEFAULT_INITIAL_AZIMUTH,
    DEFAULT_INITIAL_TILT,
    IRRADIANCE_MODELS,
    SAC_OBSERVATION_ORDER,
    TILT_MAX,
    TILT_MIN,
)
from utils.data import load_combined_data, filter_by_date
from utils.models import predict_irradiance_dni_dhi, predict_sac_action
from utils.pvlib_calc import calculate_solar_position_and_clearsky

USER_INPUT_FIELDS = [
    ("ambient_temperature", "Temperature (\u00b0C)", 30.0, -10.0, 60.0),
    ("relative_humidity", "Relative Humidity (%)", 70.0, 0.0, 100.0),
    ("cth_km", "Cloud Top Height CTH (km)", 5.0, 0.0, 20.0),
    ("cot", "Cloud Optical Thickness COT", 10.0, 0.0, 100.0),
    ("cer", "Cloud Effective Radius CER (\u00b5m)", 15.0, 0.0, 50.0),
    ("cloud_type", "Cloud Type CLTYPE", 3.0, 0.0, 10.0),
    ("aot", "Aerosol Optical Thickness AOT", 0.25, 0.0, 2.0),
    ("pv_voltage", "PV Voltage (V)", 5.0, 0.0, 50.0),
    ("pv_current", "PV Current (A)", 50.0, 0.0, 200.0),
    ("pv_power", "PV Power (W)", 250.0, 0.0, 1000.0),
    ("ldr_north", "LDR North", 2000.0, 0.0, 5000.0),
    ("ldr_south", "LDR South", 1500.0, 0.0, 5000.0),
    ("ldr_east", "LDR East", 1800.0, 0.0, 5000.0),
    ("ldr_west", "LDR West", 2200.0, 0.0, 5000.0),
]

DATASET_COLUMN_MAP = {
    "ambient_temperature": "temp",
    "relative_humidity": "hum",
    "cth_km": "CLTH",
    "cot": "CLOT",
    "cer": "CLER_23",
    "cloud_type": "CLTYPE",
    "aot": "AOT",
    "pv_voltage": "voltage",
    "pv_current": "current",
    "pv_power": "power",
    "ldr_north": "ldr1",
    "ldr_south": "ldr2",
    "ldr_east": "ldr3",
    "ldr_west": "ldr4",
}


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
        with cols[idx % 3]:
            user_values[key] = st.number_input(
                label,
                value=value,
                min_value=float(vmin),
                max_value=float(vmax),
                step=0.1,
                format="%.2f",
                key=f"{prefix}_{key}",
            )
    return user_values


def _render_sac_recommendation(
    model_choice: str,
    dt_value: datetime,
    pvlib_result: dict,
    user_values: dict,
    current_azimuth: float,
    current_tilt: float,
) -> None:
    st.divider()
    st.subheader("6. SAC Orientation Recommendation")

    irradiance_dni = None
    irradiance_dhi = None
    try:
        irradiance_dni, irradiance_dhi = predict_irradiance_dni_dhi(
            model_name=model_choice,
            temperature=user_values["ambient_temperature"],
            relative_humidity=user_values["relative_humidity"],
            clot=user_values["cot"],
            clth=user_values["cth_km"],
            cer_23=user_values["cer"],
            cltype=user_values["cloud_type"],
            aot=user_values["aot"],
            clearsky_dhi=pvlib_result["clearsky_dhi"],
            clearsky_dni=pvlib_result["clearsky_dni"],
            clearsky_ghi=pvlib_result["clearsky_ghi"],
            solar_zenith_angle=pvlib_result["solar_zenith"],
            solar_azimuth_angle=pvlib_result["solar_azimuth"],
        )
    except Exception as exc:
        st.error(f"Irradiance prediction failed: {exc}")

    st.subheader("5. Backend-Predicted Irradiance (chained model)")
    if irradiance_dni is not None:
        ic1, ic2 = st.columns(2)
        with ic1:
            metric_card("Predicted DNI (W/m\u00b2)", f"{irradiance_dni:.1f}")
        with ic2:
            metric_card("Predicted DHI (W/m\u00b2)", f"{irradiance_dhi:.1f}")
        st.caption(
            "These values feed the SAC observation as irradiance_dni and irradiance_dhi. "
            "Clear-sky values above are distinct from these predicted values."
        )
    else:
        st.plotly_chart(
            empty_chart("Irradiance prediction unavailable."), use_container_width=True
        )

    if st.button("Generate SAC Recommendation", type="primary", use_container_width=True):
        if irradiance_dni is None or irradiance_dhi is None:
            st.error(
                "Cannot generate recommendation: irradiance prediction failed."
            )
            return

        obs_values = [
            user_values["cth_km"],
            user_values["cot"],
            user_values["cer"],
            user_values["cloud_type"],
            user_values["aot"],
            user_values["pv_voltage"],
            user_values["pv_current"],
            user_values["pv_power"],
            user_values["ambient_temperature"],
            user_values["relative_humidity"],
            user_values["ldr_north"],
            user_values["ldr_south"],
            user_values["ldr_east"],
            user_values["ldr_west"],
            pvlib_result["solar_azimuth"],
            pvlib_result["solar_elevation"],
            irradiance_dni,
            irradiance_dhi,
            current_azimuth,
            current_tilt,
        ]

        observation = np.array(obs_values, dtype=np.float64)

        if observation.shape[0] != len(SAC_OBSERVATION_ORDER):
            st.error(
                f"Observation length mismatch: expected {len(SAC_OBSERVATION_ORDER)}, "
                f"got {observation.shape[0]}."
            )
            return

        try:
            delta_azimuth, delta_tilt = predict_sac_action(observation)

            # Azimuth is circular: wrap into [AZIMUTH_MIN, AZIMUTH_MAX) so the
            # 360/0 boundary behaves as a continuous rotation (matches training).
            recommended_azimuth = float(
                AZIMUTH_MIN
                + (current_azimuth + delta_azimuth - AZIMUTH_MIN)
                % (AZIMUTH_MAX - AZIMUTH_MIN)
            )
            recommended_tilt = float(
                np.clip(current_tilt + delta_tilt, TILT_MIN, TILT_MAX)
            )

            res_cols = st.columns(2)
            with res_cols[0]:
                st.metric(
                    "Recommended Panel Azimuth (\u00b0)",
                    f"{recommended_azimuth:.2f}",
                    delta=f"{delta_azimuth:+.2f}\u00b0",
                )
            with res_cols[1]:
                st.metric(
                    "Recommended Panel Tilt (\u00b0)",
                    f"{recommended_tilt:.2f}",
                    delta=f"{delta_tilt:+.2f}\u00b0",
                )

            st.subheader("SAC Action Details")
            detail_cols = st.columns(3)
            with detail_cols[0]:
                metric_card("Delta Azimuth (\u00b0)", f"{delta_azimuth:+.2f}")
            with detail_cols[1]:
                metric_card("Delta Tilt (\u00b0)", f"{delta_tilt:+.2f}")
            with detail_cols[2]:
                metric_card("Model Used", IRRADIANCE_MODELS[model_choice])

            st.caption(
                "Action = SAC policy output (delta azimuth, delta tilt). "
                "Recommended orientation = current state + action; azimuth is wrapped "
                f"circularly into [{AZIMUTH_MIN}\u00b0, {AZIMUTH_MAX}\u00b0) and tilt is "
                f"clipped to [{TILT_MIN}\u00b0, {TILT_MAX}\u00b0]."
            )

        except Exception as exc:
            st.error(f"SAC inference failed: {exc}")


def render(selected_key: str = None):
    section_header(
        "Solar Panel Orientation Optimisation",
        "Enter environmental inputs and receive a SAC-based panel azimuth and tilt recommendation.",
    )

    st.info(
        "Solar azimuth, solar elevation, solar zenith, and clear-sky irradiance are "
        "calculated automatically from the DateTime using PVLib. DNI/DHI are predicted "
        "by the selected irradiance model. Users do not enter these values directly."
    )

    model_choice = st.selectbox(
        "Irradiance prediction model (for SAC irradiance_dni/dhi inputs)",
        options=list(IRRADIANCE_MODELS.keys()),
        format_func=lambda k: IRRADIANCE_MODELS[k],
        index=0,
        help="XGBoost, Random Forest, or ANN model used to predict irradiance_dni and irradiance_dhi.",
    )

    input_mode = st.radio(
        "Input mode",
        options=["Manual Input", "Dataset (by Date)"],
        horizontal=True,
        key="sac_input_mode",
    )

    pvlib_result = None
    dt_value = None
    user_values = {}
    current_azimuth = float(DEFAULT_INITIAL_AZIMUTH)
    current_tilt = float(DEFAULT_INITIAL_TILT)

    if input_mode == "Manual Input":
        st.subheader("1. DateTime (source for PVLib calculations)")
        col_dt1, col_dt2 = st.columns(2)
        with col_dt1:
            selected_date = st.date_input("Date")
        with col_dt2:
            selected_time = st.time_input("Time", value=time(10, 0))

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

        st.subheader("3. User Environmental Inputs")
        st.caption("Irradiance (DNI/DHI/GHI) is predicted automatically by the backend.")

        _render_user_inputs(user_values, "sac")

        st.subheader("4. Current Panel State (optional)")
        col_pa, col_pt = st.columns(2)
        with col_pa:
            current_azimuth = st.number_input(
                "Current Panel Azimuth (\u00b0)",
                value=float(DEFAULT_INITIAL_AZIMUTH),
                min_value=float(AZIMUTH_MIN),
                max_value=float(AZIMUTH_MAX),
                step=1.0,
            )
        with col_pt:
            current_tilt = st.number_input(
                "Current Panel Tilt (\u00b0)",
                value=float(DEFAULT_INITIAL_TILT),
                min_value=float(TILT_MIN),
                max_value=float(TILT_MAX),
                step=1.0,
            )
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
            key="sac_dataset_date",
        )

        if selected_date is None:
            st.warning("Please select a date.")
            return

        day_df = filter_by_date(combined_df, "Datetime", selected_date)

        # Exclude records that failed quality checks or were flagged as raining,
        # since their CLP/PV readings may be invalid or negative.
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
            key="sac_dataset_row",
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
        st.subheader("3. User Environmental Inputs (from dataset record)")
        st.caption("Values below are loaded from the selected dataset record.")

        _render_user_inputs(user_values, "sac", dataset_row=selected_row)

        st.subheader("4. Current Panel State (optional)")
        col_pa, col_pt = st.columns(2)
        with col_pa:
            current_azimuth = st.number_input(
                "Current Panel Azimuth (\u00b0)",
                value=float(DEFAULT_INITIAL_AZIMUTH),
                min_value=float(AZIMUTH_MIN),
                max_value=float(AZIMUTH_MAX),
                step=1.0,
                key="sac_current_azimuth",
            )
        with col_pt:
            current_tilt = st.number_input(
                "Current Panel Tilt (\u00b0)",
                value=float(DEFAULT_INITIAL_TILT),
                min_value=float(TILT_MIN),
                max_value=float(TILT_MAX),
                step=1.0,
                key="sac_current_tilt",
            )

    _render_sac_recommendation(
        model_choice, dt_value, pvlib_result, user_values, current_azimuth, current_tilt
    )
