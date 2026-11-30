"""Reusable metric card displays."""

from __future__ import annotations

import streamlit as st


def metric_card(label: str, value, delta=None, help_text: str = None):
    """Render a single Streamlit metric with optional delta and help."""
    st.metric(
        label=label,
        value=value,
        delta=delta,
        help=help_text,
    )


def metric_row(metrics: list, columns: int = 4):
    """Render a row of metric cards.

    metrics: list of dicts with keys label, value, delta (optional), help (optional).
    """
    cols = st.columns(columns)
    for idx, m in enumerate(metrics):
        with cols[idx % columns]:
            metric_card(
                label=m["label"],
                value=m["value"],
                delta=m.get("delta"),
                help_text=m.get("help"),
            )


def section_header(title: str, subtitle: str = None):
    """Render a section header."""
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)
    st.divider()
