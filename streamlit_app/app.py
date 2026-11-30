"""Main entry point for the Solar Tracker SAC Streamlit application."""

from __future__ import annotations

import streamlit as st

from components.nav import render_sidebar
from config import PAGES
from page_modules.about import render as about_render
from page_modules.dashboard import render as dashboard_render
from page_modules.environmental_data import render as environmental_data_render
from page_modules.irradiance_prediction import render as irradiance_prediction_render
from page_modules.performance_evaluation import render as performance_evaluation_render
from page_modules.sac_optimisation import render as sac_optimisation_render

PAGE_MODULES = {
    "dashboard": dashboard_render,
    "environmental_data": environmental_data_render,
    "sac_optimisation": sac_optimisation_render,
    "irradiance_prediction": irradiance_prediction_render,
    "performance_evaluation": performance_evaluation_render,
    "about": about_render,
}


def main() -> None:
    st.set_page_config(
        page_title="Solar Tracker SAC - FYP",
        page_icon="\u2600",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    selected_key = render_sidebar()

    st.title(PAGES[selected_key])

    page_module = PAGE_MODULES[selected_key]
    page_module()


if __name__ == "__main__":
    main()
