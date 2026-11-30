"""Input loading, irradiance prediction, and daily data preparation."""

from __future__ import annotations

import json
import warnings
from datetime import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    CLEAR_SKY_COLUMN_ALIASES,
    DEFAULT_DATASET_DIR,
    DEFAULT_DHI_MODEL_PATH,
    DEFAULT_DNI_MODEL_PATH,
    DEFAULT_MISSING_COLUMN_FILL,
    IOT_STATE_COLUMNS,
    REQUIRED_STATE_COLUMNS,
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


def _resolve_feature_source(
    lookup: Mapping[str, str],
    feature_name: str,
) -> tuple[str | None, str | None]:
    """Resolve the dataset column that supplies one XGBoost feature.

    Returns ``(source_column, derivation)`` where ``derivation`` is ``None``
    for a direct column, ``"solar_zenith"`` when the feature is ``90 - altitude``
    and ``"clearsky_ghi"`` when it is derived from clear-sky DNI/DHI. Returns
    ``(None, None)`` when the feature cannot be constructed from the dataset.
    """
    aliases = XGBOOST_FEATURE_ALIASES.get(
        feature_name.strip().casefold(), (feature_name,)
    )
    source_column = _resolve_column(
        lookup, aliases, f"XGBoost feature {feature_name}", required=False
    )
    if source_column is not None:
        return source_column, None

    key = feature_name.strip().casefold()
    if key == "solar zenith angle":
        altitude_column = _resolve_column(
            lookup,
            ("Alt sun", "Solar Altitude", "solar_altitude"),
            "solar altitude for XGBoost input",
            required=False,
        )
        if altitude_column is not None:
            return altitude_column, "solar_zenith"
    elif key == "clearsky ghi":
        dni_column = _resolve_column(
            lookup,
            XGBOOST_FEATURE_ALIASES["clearsky dni"],
            "clear-sky DNI for XGBoost input",
            required=False,
        )
        dhi_column = _resolve_column(
            lookup,
            XGBOOST_FEATURE_ALIASES["clearsky dhi"],
            "clear-sky DHI for XGBoost input",
            required=False,
        )
        altitude_column = _resolve_column(
            lookup,
            ("Alt sun", "Solar Altitude", "solar_altitude"),
            "solar altitude for clear-sky GHI",
            required=False,
        )
        if dni_column is not None and dhi_column is not None and altitude_column is not None:
            # The altitude column is the anchor; DNI/DHI are looked up again in
            # the builder. Returning the altitude column keeps the tuple shape.
            return altitude_column, "clearsky_ghi"
    return None, None


def _build_xgboost_features(
    raw: pd.DataFrame,
    feature_names: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Build an XGBoost feature matrix in the model's declared feature order.

    Features that cannot be resolved or derived from the dataset are left as
    ``NaN`` (handled natively by XGBoost ``missing=np.nan``) and reported via
    the returned ``missing`` list instead of being silently substituted. The
    trained model's feature schema is never modified.
    """
    lookup = _casefold_columns(raw.columns)
    feature_data: dict[str, pd.Series] = {}
    source_columns: dict[str, str] = {}
    missing: list[str] = []
    for feature_name in feature_names:
        source_column, derivation = _resolve_feature_source(lookup, feature_name)
        if source_column is None:
            missing.append(feature_name)
            feature_data[feature_name] = np.nan
            continue
        if derivation is None:
            values = pd.to_numeric(raw[source_column], errors="coerce")
            source_columns[feature_name] = source_column
        elif derivation == "solar_zenith":
            solar_altitude = pd.to_numeric(raw[source_column], errors="coerce")
            values = 90.0 - solar_altitude
            source_columns[feature_name] = f"90 - {source_column}"
        else:  # clearsky_ghi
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
            dni_values = pd.to_numeric(raw[dni_column], errors="coerce")
            dhi_values = pd.to_numeric(raw[dhi_column], errors="coerce")
            solar_altitude = pd.to_numeric(raw[source_column], errors="coerce")
            horizontal_projection = np.maximum(
                np.sin(np.deg2rad(solar_altitude)), 0.0
            )
            values = dni_values * horizontal_projection + dhi_values
            source_columns[feature_name] = (
                f"{dni_column} * max(sin({source_column}), 0) + {dhi_column}"
            )
        feature_data[feature_name] = values.replace([np.inf, -np.inf], np.nan)

    features = pd.DataFrame(feature_data, index=raw.index)
    return features, source_columns, missing


def _predict_xgboost_irradiance(
    raw: pd.DataFrame,
    dni_model_path: Path | None,
    dhi_model_path: Path | None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, str], list[str]]:
    """Predict DNI and/or DHI with the selected XGBoost models.

    Either ``dni_model_path`` or ``dhi_model_path`` may be ``None`` to skip
    that irradiance (the caller then supplies a fallback). Returns the
    predictions (``None`` where skipped), per-model feature-source maps, and a
    list of ``"<label>:<feature>"`` entries for features left as ``NaN``.
    """
    try:
        import xgboost as xgb
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "xgboost is required to predict irradiance. "
            "Install the packages in requirement.txt."
        ) from error

    predicted_dni: np.ndarray | None = None
    predicted_dhi: np.ndarray | None = None
    feature_sources: dict[str, str] = {}
    missing_features: list[str] = []

    for label, model_path in (("dni", dni_model_path), ("dhi", dhi_model_path)):
        if model_path is None:
            continue
        if not model_path.is_file():
            raise FileNotFoundError(
                f"XGBoost irradiance model not found: {model_path}"
            )
        model = xgb.Booster()
        model.load_model(model_path)
        feature_names = model.feature_names
        if not feature_names:
            raise ValueError(f"{model_path.name} has no saved feature names.")

        features, sources, missing = _build_xgboost_features(raw, feature_names)
        if sources:
            feature_sources[label] = json.dumps(sources, sort_keys=True)
        missing_features.extend(f"{label}:{name}" for name in missing)
        if missing:
            warnings.warn(
                f"{label.upper()} XGBoost model is missing dataset features "
                f"{missing}; they are passed as NaN (handled by XGBoost).",
                stacklevel=2,
            )

        matrix = xgb.DMatrix(
            features, feature_names=list(feature_names), missing=np.nan
        )
        prediction = model.predict(matrix)
        if not np.isfinite(prediction).all():
            raise ValueError(
                f"XGBoost produced missing or infinite {label.upper()} predictions."
            )
        if label == "dni":
            predicted_dni = prediction
        else:
            predicted_dhi = prediction

    return predicted_dni, predicted_dhi, feature_sources, missing_features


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


def discover_datasets(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> list[Path]:
    """Return the supported CSV datasets available for SAC training."""
    if not dataset_dir.is_dir():
        return []
    return sorted(
        (path for path in dataset_dir.glob("*.csv") if path.is_file()),
        key=lambda path: path.name.lower(),
    )


def summarize_dataset(
    path: Path,
    *,
    dni_model_path: Path | None = None,
    dhi_model_path: Path | None = None,
) -> dict[str, Any]:
    """Inspect a dataset's columns against the SAC schema and XGBoost features.

    Reads the header only and never modifies the dataset. The result reports
    missing required columns, optional columns that will be imputed, and any
    XGBoost features that will be passed as ``NaN`` so the feature order and
    schema of each trained model are preserved.
    """
    if not path.is_file():
        raise FileNotFoundError(f"SAC dataset not found: {path}")

    columns = pd.read_csv(path, nrows=0).columns.tolist()
    lookup = _casefold_columns(columns)

    missing_required = [
        name
        for name in REQUIRED_STATE_COLUMNS
        if _resolve_column(
            lookup, STATE_COLUMN_ALIASES[name], name, required=False
        )
        is None
    ]
    imputed_optional = [
        name
        for name, aliases in STATE_COLUMN_ALIASES.items()
        if name not in REQUIRED_STATE_COLUMNS
        and _resolve_column(lookup, aliases, name, required=False) is None
    ]

    xgb_features: dict[str, Any] = {}
    for label, model_path in (("dni", dni_model_path), ("dhi", dhi_model_path)):
        if model_path is None:
            continue
        if not model_path.is_file():
            xgb_features[label] = {
                "model": str(model_path),
                "error": "model file not found",
            }
            continue
        try:
            import xgboost as xgb
        except ModuleNotFoundError:
            xgb_features[label] = {
                "model": str(model_path),
                "error": "xgboost not installed",
            }
            continue
        model = xgb.Booster()
        model.load_model(model_path)
        feature_names = list(model.feature_names or [])
        missing = [
            name
            for name in feature_names
            if _resolve_feature_source(lookup, name)[0] is None
        ]
        xgb_features[label] = {
            "model": str(model_path),
            "feature_count": len(feature_names),
            "missing_features": missing,
        }

    has_clear_sky = (
        _resolve_column(
            lookup, CLEAR_SKY_COLUMN_ALIASES["dni"], "clear-sky DNI", required=False
        )
        is not None
        and _resolve_column(
            lookup, CLEAR_SKY_COLUMN_ALIASES["dhi"], "clear-sky DHI", required=False
        )
        is not None
    )

    return {
        "path": str(path),
        "columns": columns,
        "missing_required_columns": missing_required,
        "imputed_optional_columns": imputed_optional,
        "xgboost": xgb_features,
        "has_clear_sky_fallback": has_clear_sky,
    }


def load_tracker_data(
    path: Path,
    *,
    dni_model_path: Path | None = DEFAULT_DNI_MODEL_PATH,
    dhi_model_path: Path | None = DEFAULT_DHI_MODEL_PATH,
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

    # Resolve state columns individually. Required columns (solar geometry) must
    # exist; optional columns that are absent are filled with a documented
    # constant and reported so the fixed observation schema is preserved.
    missing_required: list[str] = []
    imputed_state_columns: list[str] = []
    for canonical_name, aliases in STATE_COLUMN_ALIASES.items():
        source_column = _resolve_column(
            lookup, aliases, canonical_name, required=False
        )
        if source_column is not None:
            data[canonical_name] = pd.to_numeric(
                raw[source_column], errors="coerce"
            )
            resolved_columns[canonical_name] = source_column
        elif canonical_name in REQUIRED_STATE_COLUMNS:
            missing_required.append(canonical_name)
        else:
            data[canonical_name] = DEFAULT_MISSING_COLUMN_FILL
            imputed_state_columns.append(canonical_name)

    if missing_required:
        raise ValueError(
            "Dataset is missing required state columns that cannot be "
            f"imputed: {missing_required}. Available columns: "
            f"{raw.columns.tolist()}. Select a dataset that contains them."
        )
    if imputed_state_columns:
        warnings.warn(
            "Dataset is missing optional state columns; filling them with "
            f"{DEFAULT_MISSING_COLUMN_FILL} (recorded as imputed): "
            f"{imputed_state_columns}.",
            stacklevel=2,
        )
        resolved_columns["imputed_state_columns"] = json.dumps(
            imputed_state_columns
        )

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
    else:
        # XGBoost for whichever models were selected; clear-sky fallback for the
        # irradiance whose model was not selected (or for both when none are).
        if allow_clear_sky_fallback:
            dni_model_path = None
            dhi_model_path = None
        xgb_dni, xgb_dhi, xgboost_feature_sources, missing_features = (
            _predict_xgboost_irradiance(raw, dni_model_path, dhi_model_path)
        )
        if missing_features:
            resolved_columns["xgboost_missing_features"] = json.dumps(
                missing_features
            )

        clear_sky_dni = _resolve_column(
            lookup,
            CLEAR_SKY_COLUMN_ALIASES["dni"],
            "clear-sky DNI",
            required=False,
        )
        clear_sky_dhi = _resolve_column(
            lookup,
            CLEAR_SKY_COLUMN_ALIASES["dhi"],
            "clear-sky DHI",
            required=False,
        )

        if xgb_dni is not None:
            predicted_dni = xgb_dni
            selected_dni = f"XGBoost ({dni_model_path.name})"
            resolved_columns["dni_model_path"] = str(dni_model_path.resolve())
        else:
            if clear_sky_dni is None:
                raise ValueError(
                    "No DNI XGBoost model selected and dataset has no "
                    "clear-sky DNI column for the fallback. Available "
                    f"columns: {raw.columns.tolist()}."
                )
            predicted_dni = pd.to_numeric(raw[clear_sky_dni], errors="coerce")
            selected_dni = f"clear-sky fallback ({clear_sky_dni})"

        if xgb_dhi is not None:
            predicted_dhi = xgb_dhi
            selected_dhi = f"XGBoost ({dhi_model_path.name})"
            resolved_columns["dhi_model_path"] = str(dhi_model_path.resolve())
        else:
            if clear_sky_dhi is None:
                raise ValueError(
                    "No DHI XGBoost model selected and dataset has no "
                    "clear-sky DHI column for the fallback. Available "
                    f"columns: {raw.columns.tolist()}."
                )
            predicted_dhi = pd.to_numeric(raw[clear_sky_dhi], errors="coerce")
            selected_dhi = f"clear-sky fallback ({clear_sky_dhi})"

        if xgb_dni is not None and xgb_dhi is not None:
            irradiance_source = "xgboost_prediction"
        elif xgb_dni is None and xgb_dhi is None:
            irradiance_source = "clear_sky_development_fallback"
            warnings.warn(
                "Using clear-sky DNI/DHI for a development-only run instead "
                "of the configured XGBoost regressors.",
                stacklevel=2,
            )
        else:
            irradiance_source = "xgboost_dni_clear_sky_dhi" if xgb_dni is not None else "xgboost_dhi_clear_sky_dni"
            warnings.warn(
                f"Mixed irradiance source ({irradiance_source}): one component "
                "uses a clear-sky fallback because its XGBoost model was not "
                "selected.",
                stacklevel=2,
            )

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

    # Only apply the all-IoT-missing row drop when at least one IoT column was
    # actually present in the dataset; otherwise every row would be dropped.
    iot_columns_present = [
        column
        for column in IOT_STATE_COLUMNS
        if column not in imputed_state_columns
    ]
    if iot_columns_present:
        all_iot_missing = data.loc[:, iot_columns_present].isna().all(axis=1)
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
