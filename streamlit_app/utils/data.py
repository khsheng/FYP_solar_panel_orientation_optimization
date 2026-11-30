"""Data loading helpers for the Streamlit app.

Reads existing CSV outputs and datasets without modifying them.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd

from config import (
    COMBINED_CSV_PATH,
    EVAL_METRICS_PATH,
    EVAL_TRAJECTORIES_PATH,
    PVLIB_DATA_PATH,
)

TIMEZONE = "Asia/Kuala_Lumpur"


@functools.lru_cache(maxsize=1)
def load_combined_data() -> pd.DataFrame:
    """Load the combined experiment dataset (cached)."""
    path = Path(COMBINED_CSV_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Combined dataset not found: {path}")
    df = pd.read_csv(path)
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    if df["Datetime"].dt.tz is None:
        df["Datetime"] = df["Datetime"].dt.tz_localize(TIMEZONE)
    else:
        df["Datetime"] = df["Datetime"].dt.tz_convert(TIMEZONE)
    df = df.dropna(subset=["Datetime"]).sort_values("Datetime", kind="stable")
    return df.reset_index(drop=True)


@functools.lru_cache(maxsize=1)
def load_pvlib_data() -> pd.DataFrame:
    """Load the PVLib solar position + clear-sky dataset (cached)."""
    path = Path(PVLIB_DATA_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"PVLib dataset not found: {path}")
    df = pd.read_csv(path)
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    if df["Datetime"].dt.tz is None:
        df["Datetime"] = df["Datetime"].dt.tz_localize(TIMEZONE)
    else:
        df["Datetime"] = df["Datetime"].dt.tz_convert(TIMEZONE)
    df = df.dropna(subset=["Datetime"]).sort_values("Datetime", kind="stable")
    return df.reset_index(drop=True)


@functools.lru_cache(maxsize=1)
def load_evaluation_trajectories() -> pd.DataFrame:
    """Load SAC evaluation trajectories (cached)."""
    path = Path(EVAL_TRAJECTORIES_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation trajectories not found: {path}")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


@functools.lru_cache(maxsize=1)
def load_evaluation_metrics() -> pd.DataFrame:
    """Load SAC evaluation summary metrics (cached)."""
    path = Path(EVAL_METRICS_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation metrics not found: {path}")
    return pd.read_csv(path)


def filter_by_date(df: pd.DataFrame, date_column, selected_date):
    """Filter a DataFrame to rows matching a selected date."""
    if selected_date is None:
        return df
    target = pd.Timestamp(selected_date).date()
    mask = df[date_column].dt.date == target
    return df.loc[mask].copy()
