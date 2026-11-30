"""Sidebar navigation component."""

from __future__ import annotations

import streamlit as st

from config import PAGES


def render_sidebar() -> str:
    """Render the sidebar navigation and return the selected page key."""
    with st.sidebar:
        st.title("Solar Tracker SAC")
        st.caption("Dual-Axis Solar Panel Orientation Optimisation")
        st.divider()

        st.subheader("Navigation")
        page_keys = list(PAGES.keys())
        page_labels = [PAGES[k] for k in page_keys]

        # Use the query param to persist selection across reruns if present
        default_index = 0
        if "selected_page" in st.session_state:
            try:
                default_index = page_keys.index(st.session_state["selected_page"])
            except ValueError:
                default_index = 0

        selected_label = st.radio(
            "Go to",
            options=page_labels,
            index=default_index,
            label_visibility="collapsed",
        )

        selected_key = page_keys[page_labels.index(selected_label)]
        st.session_state["selected_page"] = selected_key

        st.divider()
        st.subheader("Site Configuration")
        st.markdown(
            "- **Timezone:** Asia/Kuala_Lumpur\n"
            "- **Latitude:** 2.4500° N\n"
            "- **Longitude:** 102.7000° E\n"
        )
        st.divider()
        st.caption("Final Year Project  \nSAC-Based Dual-Axis Solar Tracking")

    return selected_key
