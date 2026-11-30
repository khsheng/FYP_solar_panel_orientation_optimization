"""Reusable Plotly chart components."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def line_chart(
    x,
    y,
    title: str,
    x_title: str = "",
    y_title: str = "",
    color: str = "#1f77b4",
    height: int = 400,
):
    """Simple single-trace line chart."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x, y=y, mode="lines", name=title, line=dict(color=color))
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
    )
    return fig


def multi_line_chart(
    series: dict,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 400,
):
    """Multiple line traces keyed by label -> (x, y)."""
    fig = go.Figure()
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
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
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def bar_chart(
    x,
    y,
    title: str,
    x_title: str = "",
    y_title: str = "",
    color: str = "#1f77b4",
    height: int = 400,
    text_template: str = None,
):
    """Single-series bar chart."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x,
            y=y,
            marker_color=color,
            text=text_template,
            textposition="outside" if text_template else None,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
        uniformtext_minsize=8,
        uniformtext_mode="hide",
    )
    return fig


def grouped_bar_chart(
    x,
    series: dict,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 400,
):
    """Grouped bar chart keyed by label -> values."""
    fig = go.Figure()
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    for i, (label, values) in enumerate(series.items()):
        fig.add_trace(
            go.Bar(
                name=label,
                x=x,
                y=values,
                marker_color=colors[i % len(colors)],
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_white",
        margin=dict(l=60, r=20, t=60, b=60),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def empty_chart(message: str = "No data available", height: int = 300):
    """Return an empty figure with a message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#666"),
    )
    fig.update_layout(
        height=height,
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig
