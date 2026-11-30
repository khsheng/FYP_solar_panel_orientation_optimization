"""Main entry point for the Solar Tracker SAC Streamlit application."""

from __future__ import annotations

import streamlit as st

from components.nav import render_sidebar
from config import PAGES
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
}

# Keep cached navigation config aligned with the pages this app can render.
for page_key in tuple(PAGES):
    if page_key not in PAGE_MODULES:
        del PAGES[page_key]


def main() -> None:
    st.set_page_config(
        page_title="Solar Tracker SAC - FYP",
        page_icon="\u2600",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if st.session_state.get("selected_page") not in PAGE_MODULES:
        st.session_state.pop("selected_page", None)

    selected_key = render_sidebar()
    if selected_key not in PAGE_MODULES:
        selected_key = next(iter(PAGE_MODULES))
        st.session_state["selected_page"] = selected_key

    st.title(PAGES[selected_key])

    page_module = PAGE_MODULES[selected_key]
    page_module()


if __name__ == "__main__":
    main()
