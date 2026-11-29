"""Input loading, irradiance prediction, and daily data preparation."""

from __future__ import annotations

import json
import warnings
from datetime import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    CLEAR_SKY_COLUMN_ALIASES,
    DEFAULT_DHI_MODEL_PATH,
    DEFAULT_DNI_MODEL_PATH,
    IOT_STATE_COLUMNS,
    STATE_COLUMN_ALIASES,
    STATE_COLUMNS,
    TIMEZONE,
    XGBOOST_FEATURE_ALIASES,
)


def _casefold_columns(columns: Iterable[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for column in columns:
        key = column.strip().casefold()
        if key in lookup and lookup[key] != column:
            raise ValueError(
                "Column names are ambiguous when compared case-insensitively: "
                f"{lookup[key]!r} and {column!r}."
            )
        lookup[key] = column
    return lookup


def _resolve_column(
    lookup: Mapping[str, str],
    aliases: Sequence[str],
    label: str,
    *,
    required: bool = True,
) -> str | None:
    for alias in aliases:
        match = lookup.get(alias.strip().casefold())
        if match is not None:
            return match
    if required:
        raise ValueError(
            f"Missing {label} column. Accepted names: {list(aliases)}"
        )
    return None


def _predict_xgboost_irradiance(
    raw: pd.DataFrame,
    dni_model_path: Path,
    dhi_model_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Predict DNI/DHI with matching XGBoost models and their declared features."""
    for model_path in (dni_model_path, dhi_model_path):
        if not model_path.is_file():
            raise FileNotFoundError(f"XGBoost irradiance model not found: {model_path}")

    try:
        import xgboost as xgb
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "xgboost is required to predict irradiance. "
            "Install the packages in requirement.txt."
        ) from error

    dni_model = xgb.Booster()
    dni_model.load_model(dni_model_path)
    dhi_model = xgb.Booster()
    dhi_model.load_model(dhi_model_path)
    feature_names = dni_model.feature_names
    if not feature_names:
        raise ValueError(f"{dni_model_path.name} has no saved feature names.")
    if dhi_model.feature_names != feature_names:
        raise ValueError(
            "DNI and DHI XGBoost models require different feature columns."
        )

    lookup = _casefold_columns(raw.columns)
    feature_data: dict[str, pd.Series] = {}
    source_columns: dict[str, str] = {}
    for feature_name in feature_names:
        aliases = XGBOOST_FEATURE_ALIASES.get(
            feature_name.strip().casefold(), (feature_name,)
        )
        source_column = _resolve_column(
            lookup, aliases, f"XGBoost feature {feature_name}", required=False
        )
        if source_column is not None:
            values = pd.to_numeric(raw[source_column], errors="coerce")
            source_columns[feature_name] = source_column
        elif feature_name.strip().casefold() == "solar zenith angle":
            altitude_column = _resolve_column(
                lookup,
                ("Alt sun", "Solar Altitude", "solar_altitude"),
                "solar altitude for XGBoost input",
            )
            values = 90.0 - pd.to_numeric(
                raw[altitude_column], errors="coerce"
            )
            source_columns[feature_name] = f"90 - {altitude_column}"
        elif feature_name.strip().casefold() == "clearsky ghi":
            dni_column = _resolve_column(
                lookup,
                XGBOOST_FEATURE_ALIASES["clearsky dni"],
                "clear-sky DNI for XGBoost input",
            )
            dhi_column = _resolve_column(
                lookup,
                XGBOOST_FEATURE_ALIASES["clearsky dhi"],
                "clear-sky DHI for XGBoost input",
            )
            altitude_column = _resolve_column(
                lookup,
                ("Alt sun", "Solar Altitude", "solar_altitude"),
                "solar altitude for clear-sky GHI",
            )
            dni_values = pd.to_numeric(raw[dni_column], errors="coerce")
            dhi_values = pd.to_numeric(raw[dhi_column], errors="coerce")
            solar_zenith = 90.0 - pd.to_numeric(
                raw[altitude_column], errors="coerce"
            )
            horizontal_projection = np.maximum(
                np.cos(np.deg2rad(solar_zenith)), 0.0
            )
            values = dni_values * horizontal_projection + dhi_values
            source_columns[feature_name] = (
                f"{dni_column} * max(cos(90 - {altitude_column}), 0) "
                f"+ {dhi_column}"
            )
        else:
            raise ValueError(
                f"Cannot construct XGBoost feature {feature_name!r} from "
                f"columns {raw.columns.tolist()}."
            )
        feature_data[feature_name] = values.replace([np.inf, -np.inf], np.nan)

    features = pd.DataFrame(feature_data, index=raw.index)
    matrix = xgb.DMatrix(features, feature_names=feature_names, missing=np.nan)
    predicted_dni = dni_model.predict(matrix)
    predicted_dhi = dhi_model.predict(matrix)
    if not np.isfinite(predicted_dni).all() or not np.isfinite(predicted_dhi).all():
        raise ValueError("XGBoost produced missing or infinite DNI/DHI predictions.")
    return predicted_dni, predicted_dhi, source_columns


def _between_times(
    timestamps: pd.Series, start_time: time, end_time: time
) -> pd.Series:
    clock_values = timestamps.dt.time
    if start_time <= end_time:
        return (clock_values >= start_time) & (clock_values <= end_time)
    return (clock_values >= start_time) | (clock_values <= end_time)


def _parse_local_timestamps(values: pd.Series) -> pd.Series:
    """Parse aware values or localize naive values without an eight-hour shift."""
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.isna().any():
        raise ValueError("Dataset contains missing timestamps.")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize(TIMEZONE)
    return timestamps.dt.tz_convert(TIMEZONE)


def load_tracker_data(
    path: Path,
    *,
    dni_model_path: Path = DEFAULT_DNI_MODEL_PATH,
    dhi_model_path: Path = DEFAULT_DHI_MODEL_PATH,
    dni_column: str | None = None,
    dhi_column: str | None = None,
    ghi_column: str | None = None,
    allow_clear_sky_fallback: bool = False,
    start_time: time = time(9, 0),
    end_time: time = time(18, 0),
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load, validate, and canonicalize tracker inputs from one CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"SAC dataset not found: {path}")

    raw = pd.read_csv(path)
    lookup = _casefold_columns(raw.columns)
    timestamp_column = _resolve_column(
        lookup,
        ("Datetime", "datetime_malaysia", "timestamp"),
        "timestamp",
    )
    assert timestamp_column is not None
    timestamps = _parse_local_timestamps(raw[timestamp_column])
    if timestamps.duplicated().any():
        duplicate_count = int(timestamps.duplicated(keep=False).sum())
        raise ValueError(f"Dataset contains {duplicate_count} duplicate timestamps.")

    data = pd.DataFrame({"timestamp": timestamps})
    resolved_columns: dict[str, str] = {"timestamp": timestamp_column}
    for canonical_name, aliases in STATE_COLUMN_ALIASES.items():
        source_column = _resolve_column(lookup, aliases, canonical_name)
        assert source_column is not None
        data[canonical_name] = pd.to_numeric(
            raw[source_column], errors="coerce"
        )
        resolved_columns[canonical_name] = source_column

    if bool(dni_column) != bool(dhi_column):
        raise ValueError(
            "Pass both --dni-column and --dhi-column to use precomputed "
            "irradiance, or neither to use the XGBoost models."
        )
    if dni_column and dhi_column:
        selected_dni = _resolve_column(
            lookup, (dni_column,), "estimated DNI", required=True
        )
        selected_dhi = _resolve_column(
            lookup, (dhi_column,), "estimated DHI", required=True
        )
        irradiance_source = "provided_prediction_columns"
        predicted_dni = pd.to_numeric(raw[selected_dni], errors="coerce")
        predicted_dhi = pd.to_numeric(raw[selected_dhi], errors="coerce")
        xgboost_feature_sources: dict[str, str] = {}
    elif allow_clear_sky_fallback:
        selected_dni = _resolve_column(
            lookup, CLEAR_SKY_COLUMN_ALIASES["dni"], "clear-sky DNI"
        )
        selected_dhi = _resolve_column(
            lookup, CLEAR_SKY_COLUMN_ALIASES["dhi"], "clear-sky DHI"
        )
        predicted_dni = pd.to_numeric(raw[selected_dni], errors="coerce")
        predicted_dhi = pd.to_numeric(raw[selected_dhi], errors="coerce")
        irradiance_source = "clear_sky_development_fallback"
        xgboost_feature_sources = {}
        warnings.warn(
            "Using clear-sky DNI/DHI for a development-only run instead of "
            "the configured XGBoost regressors.",
            stacklevel=2,
        )
    else:
        predicted_dni, predicted_dhi, xgboost_feature_sources = (
            _predict_xgboost_irradiance(
                raw,
                dni_model_path,
                dhi_model_path,
            )
        )
        selected_dni = f"XGBoost ({dni_model_path.name})"
        selected_dhi = f"XGBoost ({dhi_model_path.name})"
        irradiance_source = "xgboost_prediction"
        resolved_columns["dni_model_path"] = str(dni_model_path.resolve())
        resolved_columns["dhi_model_path"] = str(dhi_model_path.resolve())

    assert selected_dni is not None and selected_dhi is not None
    if irradiance_source == "clear_sky_development_fallback":
        if ghi_column:
            raise ValueError(
                "--ghi-column cannot be combined with the clear-sky fallback; "
                "fallback GHI must come from the same clear-sky dataset."
            )
        selected_ghi = _resolve_column(
            lookup,
            CLEAR_SKY_COLUMN_ALIASES["ghi"],
            "clear-sky GHI",
            required=False,
        )
    elif ghi_column:
        selected_ghi = _resolve_column(
            lookup, (ghi_column,), "estimated GHI", required=True
        )
    else:
        selected_ghi = None

    data["_dni"] = np.asarray(predicted_dni, dtype=np.float64)
    data["_dhi"] = np.asarray(predicted_dhi, dtype=np.float64)
    if selected_ghi is None:
        data["_ghi"] = np.nan
    else:
        data["_ghi"] = pd.to_numeric(raw[selected_ghi], errors="coerce")
        resolved_columns["reward_ghi"] = selected_ghi

    resolved_columns["reward_dni"] = selected_dni
    resolved_columns["reward_dhi"] = selected_dhi
    resolved_columns["xgboost_feature_sources"] = json.dumps(
        xgboost_feature_sources, sort_keys=True
    )
    resolved_columns["irradiance_source"] = irradiance_source

    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Negative satellite retrievals are fill/error values, not physical states.
    for column in ("cth_km", "cot", "cer", "aot"):
        data.loc[data[column] < 0, column] = np.nan
    data["_dni"] = data["_dni"].clip(lower=0)
    data["_dhi"] = data["_dhi"].clip(lower=0)
    data["_ghi"] = data["_ghi"].clip(lower=0)
    data["irradiance_dni"] = data["_dni"]
    data["irradiance_dhi"] = data["_dhi"]
    resolved_columns["irradiance_dni"] = selected_dni
    resolved_columns["irradiance_dhi"] = selected_dhi

    quality_column = _resolve_column(
        lookup, ("data_quality_pass",), "data-quality flag", required=False
    )
    if quality_column is not None:
        quality_pass = (
            raw[quality_column]
            .astype("string")
            .str.strip()
            .str.casefold()
            .map({"true": True, "1": True, "false": False, "0": False})
        )
        failed_quality = quality_pass.eq(False)
        if failed_quality.any():
            warnings.warn(
                f"Dropping {int(failed_quality.sum()):,} rows that failed "
                "the local-sensor data-quality check.",
                stacklevel=2,
            )
            data = data.loc[~failed_quality]

    all_iot_missing = data.loc[:, IOT_STATE_COLUMNS].isna().all(axis=1)
    if all_iot_missing.any():
        warnings.warn(
            f"Dropping {int(all_iot_missing.sum()):,} rows with all IoT "
            "state values missing.",
            stacklevel=2,
        )
        data = data.loc[~all_iot_missing]

    data = data.loc[_between_times(data["timestamp"], start_time, end_time)]
    data = data.dropna(subset=["_dni", "_dhi"]).sort_values(
        "timestamp", kind="stable"
    )
    data = data.reset_index(drop=True)
    if data.empty:
        raise ValueError(
            "No usable rows remain after daylight filtering and irradiance "
            "validation."
        )
    
    data["date"] = data["timestamp"].dt.date
    missing_fractions = data.loc[:, STATE_COLUMNS].isna().mean()
    for column, fraction in missing_fractions.items():
        if fraction >= 0.2:
            warnings.warn(
                f"State column {column!r} is missing in {fraction:.1%} of "
                "usable rows and will be median-imputed from training data.",
                stacklevel=2,
            )

    return data, resolved_columns


def chronological_day_split(
    data: pd.DataFrame, test_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the latest complete dates for leakage-free evaluation."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    dates = sorted(data["date"].unique())
    if len(dates) < 2:
        raise ValueError("At least two calendar dates are required to train/test.")
    test_day_count = max(1, int(np.ceil(len(dates) * test_fraction)))
    if test_day_count >= len(dates):
        test_day_count = len(dates) - 1
    test_dates = set(dates[-test_day_count:])
    train = data.loc[~data["date"].isin(test_dates)].reset_index(drop=True)
    test = data.loc[data["date"].isin(test_dates)].reset_index(drop=True)
    return train, test


def daily_episodes(data: pd.DataFrame) -> list[np.ndarray]:
    """Return row positions grouped by date."""
    episodes: list[np.ndarray] = []
    for _, group in data.groupby("date", sort=True):
        episodes.append(group.index.to_numpy(dtype=np.int64))
    if not episodes:
        raise ValueError("No daily episodes are available.")
    return episodes
