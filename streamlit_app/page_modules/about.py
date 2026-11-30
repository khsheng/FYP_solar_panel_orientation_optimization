"""About the Project page."""

from __future__ import annotations

import streamlit as st

from components.metrics import section_header


def render(selected_key: str = None):
    section_header(
        "About the Project",
        "Dual-Axis Solar Panel Orientation Optimisation Using Soft Actor-Critic (SAC)",
    )

    st.markdown("### Project Background")
    st.write(
        "Solar photovoltaic (PV) systems deliver maximum energy when the panel surface "
        "is oriented normal to the incoming solar irradiance. Because the sun's position "
        "changes continuously throughout the day and across seasons, fixed-tilt installations "
        "suffer from suboptimal energy capture. Dual-axis solar tracking addresses this by "
        "adjusting both panel azimuth and tilt to follow the sun. This project demonstrates "
        "a reinforcement-learning-based tracker using Soft Actor-Critic (SAC) to optimise "
        "dual-axis panel orientation in real time."
    )

    st.markdown("### Problem Statement")
    st.write(
        "Fixed-horizontal and rule-based trackers do not adapt to changing atmospheric "
        "conditions such as cloud cover, aerosol loading, and temperature. Rule-based "
        "trackers also incur excessive actuator movement by chasing the sun's position "
        "greedily. There is a need for an intelligent tracking policy that maximises energy "
        "gain while minimising actuator wear, using environmental measurements as inputs."
    )

    st.markdown("### Research Objectives")
    st.write(
        "- Develop a SAC-based dual-axis solar tracking policy that recommends panel "
        "azimuth and tilt from environmental observations.\n"
        "- Integrate PVLib solar position and clear-sky irradiance calculations with "
        "trained irradiance prediction models (XGBoost, Random Forest, ANN).\n"
        "- Evaluate SAC tracking against rule-based sun tracking and fixed-horizontal "
        "baselines using actual measured data.\n"
        "- Deliver an interactive Streamlit dashboard to visualise environmental data, "
        "irradiance predictions, and tracking performance."
    )

    st.markdown("### System Architecture")
    st.write(
        "The system consists of:\n"
        "1. **Data layer**: Himawari-8 satellite, NSRDB, and local sensor datasets "
        "combined and processed into a unified time-series.\n"
        "2. **PVLib layer**: Solar position (azimuth, elevation, zenith) and clear-sky "
        "irradiance (DNI, DHI, GHI) computed from DateTime.\n"
        "3. **Irradiance prediction layer**: XGBoost / Random Forest / ANN models predict "
        "DNI and DHI from environmental inputs.\n"
        "4. **SAC layer**: A trained Soft Actor-Critic policy maps a 20-dimensional "
        "normalised observation to a (delta azimuth, delta tilt) action.\n"
        "5. **Streamlit frontend**: Six-page interactive dashboard for visualisation and inference."
    )

    st.markdown("### Methodology")
    st.write(
        "1. **Data collection and processing**: Datasets from Himawari-8 (cloud features), "
        "NSRDB (irradiance), and local experiment sensors (PV and LDR readings) are joined "
        "by datetime and median-imputed.\n"
        "2. **PVLib calculations**: Solar position and clear-sky irradiance are computed "
        "using the Ineichen clear-sky model at the project site (Kuala Lumpur, Malaysia).\n"
        "3. **Irradiance prediction**: XGBoost, Random Forest, and ANN models are trained "
        "to predict DNI and DHI from environmental and clear-sky features.\n"
        "4. **SAC training**: A Gymnasium continuous-control environment simulates a dual-axis "
        "tracker. SAC learns a policy maximising global tilted irradiance (GTI) over daily "
        "episodes, with observation normalisation (median + z-score) and action clipping to "
        "mechanical limits.\n"
        "5. **Evaluation**: SAC, rule-based tracking, and fixed-horizontal policies are "
        "evaluated on a holdout test window (2026-07-15 to 2026-07-22), with energy gain and "
        "actuator movement computed per strategy.\n"
        "6. **Streamlit visualisation**: Results and live inference are presented through "
        "interactive charts and metric cards."
    )

    st.markdown("### Technologies Used")
    st.write(
        "- **Python** with **Streamlit** for the web frontend\n"
        "- **Plotly** for interactive charts\n"
        "- **pandas / NumPy** for data handling\n"
        "- **PVLib** for solar position and clear-sky irradiance calculations\n"
        "- **XGBoost, scikit-learn** (Random Forest, MLP) for irradiance prediction\n"
        "- **PyTorch + Stable-Baselines3** for SAC reinforcement learning\n"
        "- **Gymnasium** for the solar tracking environment"
    )

    st.divider()
    st.caption(
        "Final Year Project - Dual-Axis Solar Panel Orientation Optimisation "
        "Using Soft Actor-Critic (SAC). Site: Kuala Lumpur, Malaysia "
        "(2.4500\u00b0 N, 102.7000\u00b0 E)."
    )
