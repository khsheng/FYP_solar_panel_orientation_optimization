"""Inference helpers for the trained DNI and DHI XGBoost models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


# XGBoost models are grouped by their source dataset stem.
SELECTED_DATASET_NAME: str = "irradiance_prediction_withoutARP_combined.csv"
SELECTED_DATASET_STEM: str = Path(SELECTED_DATASET_NAME).stem
MODEL_DIR = Path(__file__).resolve().parent / "models" / SELECTED_DATASET_STEM


@lru_cache(maxsize=1)
def _load_models() -> tuple[xgb.Booster, xgb.Booster]:
    """Load each model once and check its feature order against inference."""
    dni_model = xgb.Booster()
    dni_model.load_model(MODEL_DIR / "dni_xgb.json")
    dhi_model = xgb.Booster()
    dhi_model.load_model(MODEL_DIR / "dhi_xgb.json")

    return dni_model, dhi_model


@lru_cache(maxsize=1)
def _load_preprocessors() -> tuple[dict, dict]:
    """Load the fitted preprocessors saved alongside each XGBoost model."""
    dni_path = MODEL_DIR / "dni_preprocessor.joblib"
    dhi_path = MODEL_DIR / "dhi_preprocessor.joblib"
    if not dni_path.is_file():
        raise FileNotFoundError(f"Preprocessor not found: {dni_path}")
    if not dhi_path.is_file():
        raise FileNotFoundError(f"Preprocessor not found: {dhi_path}")
    dni_payload = joblib.load(str(dni_path))
    dhi_payload = joblib.load(str(dhi_path))
    return dni_payload, dhi_payload


def _numeric_input(
    environment: Mapping[str, object],
    column: str,
    *,
    optional: bool = False,
) -> float:
    if column not in environment:
        if optional:
            return float("nan")
        raise ValueError(f"Missing required irradiance input: {column}")

    raw_value = environment[column]
    if raw_value is None or pd.isna(raw_value):
        if optional:
            return float("nan")
        raise ValueError(f"Required irradiance input {column!r} is missing")

    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Irradiance input {column!r} must be numeric"
        ) from exc

    if not np.isfinite(value):
        if optional and np.isnan(value):
            return value
        raise ValueError(f"Irradiance input {column!r} must be finite")
    return value


def _feature_row(
    environment: Mapping[str, object], feature_columns: list[str]
) -> pd.DataFrame:
    """Map dataset columns to the exact ordered model feature schema."""
    altitude = _numeric_input(environment, "Alt sun")
    zenith = 90.0 - altitude
    azimuth = _numeric_input(environment, "Az sun")
    if not 0.0 <= azimuth <= 360.0:
        raise ValueError("Solar azimuth must be in [0, 360]")

    source_columns = {
        "Temperature": "temp",
        "Clearsky DHI": "DHI clear",
        "Clearsky DNI": "DNI clear",
        "Clearsky GHI": "GHI clear",
        "Relative Humidity": "hum",
        "Solar Zenith Angle": None,
        "Solar Azimuth Angle": None,
        "CLOT": "CLOT",
        "CLTH": "CLTH",
        "CLER_23": "CLER_23",
        "CLTYPE": "CLTYPE",
        "AOT": "AOT",
    }

    values = {}
    for feature in feature_columns:
        source = source_columns[feature]
        if feature == "Solar Zenith Angle":
            values[feature] = zenith
        elif feature == "Solar Azimuth Angle":
            values[feature] = azimuth
        else:
            values[feature] = _numeric_input(
                environment,
                source,
                optional=feature == "AOT",
            )

    return pd.DataFrame(
        [[values[feature] for feature in feature_columns]],
        columns=feature_columns,
        dtype=np.float64,
    )


def _validate_prediction(name: str, prediction: object) -> float:
    values = np.asarray(prediction, dtype=np.float64)
    if values.shape != (1,):
        raise ValueError(f"{name} model must return exactly one prediction")

    value = float(values[0])
    if not np.isfinite(value):
        raise ValueError(f"{name} prediction is not finite")
    return max(value, 0.0)


def predict_dni_dhi(
    environment: Mapping[str, object],
) -> tuple[float, float]:
    """Predict current DNI and DHI in W/m² from environmental measurements.

    Features are imputed and standardized using the same preprocessing
    pipeline fit during training (SimpleImputer + StandardScaler), then
    passed to the XGBoost boosters.
    """
    dni_payload, dhi_payload = _load_preprocessors()
    dni_model, dhi_model = _load_models()

    dni_feature_columns = dni_payload["feature_columns"]
    dhi_feature_columns = dhi_payload["feature_columns"]

    dni_features = _feature_row(environment, dni_feature_columns)
    dhi_features = _feature_row(environment, dhi_feature_columns)

    dni_preprocessed = dni_payload["preprocessor"].transform(dni_features)
    dhi_preprocessed = dhi_payload["preprocessor"].transform(dhi_features)

    dni_matrix = xgb.DMatrix(
        dni_preprocessed, feature_names=dni_feature_columns
    )
    dhi_matrix = xgb.DMatrix(
        dhi_preprocessed, feature_names=dhi_feature_columns
    )

    dni = _validate_prediction("DNI", dni_model.predict(dni_matrix))
    dhi = _validate_prediction("DHI", dhi_model.predict(dhi_matrix))
    return dni, dhi
