"""Tests for interactive dataset/model selection and column handling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from model_training.sac_tracker.config import (
    DEFAULT_DATASET_DIR,
    DEFAULT_DHI_MODEL_PATH,
    DEFAULT_DNI_MODEL_PATH,
    DEFAULT_END_TIME,
    DEFAULT_START_TIME,
)
from model_training.sac_tracker.data import (
    discover_datasets,
    load_tracker_data,
    summarize_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_discover_datasets_finds_combined_csvs():
    datasets = discover_datasets(DEFAULT_DATASET_DIR)
    names = [path.name for path in datasets]
    assert "orientation_optimisation_combined.csv" in names
    assert all(name.endswith(".csv") for name in names)
    # Sorted, deterministic order.
    assert names == sorted(names, key=str.lower)


def test_discover_datasets_missing_dir_returns_empty(tmp_path):
    assert discover_datasets(tmp_path / "does_not_exist") == []


def test_summarize_dataset_reports_imputed_optional_columns():
    path = DEFAULT_DATASET_DIR / "orientation_optimisation_withoutARP_combined.csv"
    if not path.is_file():
        pytest.skip(f"Dataset not available: {path.name}")
    summary = summarize_dataset(
        path,
        dni_model_path=DEFAULT_DNI_MODEL_PATH,
        dhi_model_path=DEFAULT_DHI_MODEL_PATH,
    )
    assert summary["missing_required_columns"] == []
    assert "aot" in summary["imputed_optional_columns"]
    assert summary["has_clear_sky_fallback"] is True
    # The selected XGBoost model is inspected and exposes its feature count.
    assert summary["xgboost"]["dni"]["feature_count"] > 0


def test_summarize_dataset_flags_missing_required_columns():
    path = DEFAULT_DATASET_DIR / "irradiance_prediction_combined.csv"
    summary = summarize_dataset(path)
    # NSRDB uses "Solar Azimuth Angle" / "Solar Zenith Angle", not the aliases.
    assert "solar_azimuth" in summary["missing_required_columns"]
    assert "solar_altitude" in summary["missing_required_columns"]


def test_load_tracker_data_dni_only_uses_clear_sky_dhi_fallback():
    path = DEFAULT_DATASET_DIR / "orientation_optimisation_withoutARP_combined.csv"
    if not path.is_file():
        pytest.skip(f"Dataset not available: {path.name}")
    data, resolved = load_tracker_data(
        path,
        dni_model_path=DEFAULT_DNI_MODEL_PATH,
        dhi_model_path=None,
        start_time=DEFAULT_START_TIME,
        end_time=DEFAULT_END_TIME,
    )
    assert resolved["irradiance_source"] == "xgboost_dni_clear_sky_dhi"
    assert resolved["reward_dni"].startswith("XGBoost")
    assert "clear-sky" in resolved["reward_dhi"]
    # Optional columns are recorded as imputed, not silently dropped.
    assert "aot" in resolved["imputed_state_columns"]
    assert not data.empty


def test_load_tracker_data_missing_required_columns_raises(tmp_path):
    # A dataset with a timestamp but no solar geometry columns.
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame(
        {
            "Datetime": ["2026-06-01 10:00:00"],
            "CLOT": [1.0],
        }
    ).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="required state columns"):
        load_tracker_data(
            csv_path,
            dni_model_path=None,
            dhi_model_path=None,
            start_time=DEFAULT_START_TIME,
            end_time=DEFAULT_END_TIME,
        )


def test_load_tracker_data_missing_model_file_raises():
    path = DEFAULT_DATASET_DIR / "orientation_optimisation_combined.csv"
    with pytest.raises(FileNotFoundError):
        load_tracker_data(
            path,
            dni_model_path=PROJECT_ROOT / "nope_dni.json",
            dhi_model_path=None,
            start_time=DEFAULT_START_TIME,
            end_time=DEFAULT_END_TIME,
        )