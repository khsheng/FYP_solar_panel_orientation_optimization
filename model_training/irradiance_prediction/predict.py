"""Inference helpers for the trained DNI and DHI XGBoost models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import xgboost as xgb


MODEL_FEATURES: tuple[str, ...] = (
    "Temperature",
    "Clearsky DHI",
    "Clearsky DNI",
    "Clearsky GHI",
    "Relative Humidity",
    "Solar Zenith Angle",
    "Solar Azimuth Angle",
    "CLOT",
    "CLTH",
    "CLER_23",
    "CLTYPE",
    "AOT",
)

# XGBoost models are grouped by their source dataset stem.
SELECTED_DATASET_NAME: str = "irradiance_prediction_withoutARP_combined.csv"
SELECTED_DATASET_STEM: str = Path(SELECTED_DATASET_NAME).stem
MODEL_DIR = Path(__file__).resolve().parent / "models" / SELECTED_DATASET_STEM
OPTIONAL_MODEL_FEATURES = frozenset(("CLTYPE", "AOT"))


@lru_cache(maxsize=1)
def _load_models() -> tuple[xgb.Booster, xgb.Booster]:
    """Load each model once and check its feature order against inference."""
    dni_model = xgb.Booster()
    dni_model.load_model(MODEL_DIR / "dni_xgb.json")
    dhi_model = xgb.Booster()
    dhi_model.load_model(MODEL_DIR / "dhi_xgb.json")

    expected_features = list(MODEL_FEATURES)
    if dni_model.feature_names != expected_features:
        raise ValueError("DNI model feature names/order do not match inference inputs")
    if dhi_model.feature_names != expected_features:
        raise ValueError("DHI model feature names/order do not match inference inputs")

    return dni_model, dhi_model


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


def _feature_row(environment: Mapping[str, object]) -> pd.DataFrame:
    """Map dataset columns to the exact ordered model feature schema."""
    altitude = _numeric_input(environment, "Alt sun")

    azimuth = _numeric_input(environment, "Az sun")
    if not 0.0 <= azimuth <= 360.0:
        raise ValueError("Solar azimuth must be in [0, 360]")

    source_columns = {
        "Temperature": "temp",
        "Clearsky DHI": "DHI clear",
        "Clearsky DNI": "DNI clear",
        "Clearsky GHI": "GHI clear",
        "Relative Humidity": "hum",
        "Solar Altitude Angle": None,
        "Solar Azimuth Angle": None,
        "CLOT": "CLOT",
        "CLTH": "CLTH",
        "CLER_23": "CLER_23",
        "CLTYPE": "CLTYPE",
        "AOT": "AOT",
    }

    values = {}
    for feature in MODEL_FEATURES:
        source = source_columns[feature]
        if feature == "Solar Altitude Angle":
            values[feature] = altitude
        elif feature == "Solar Azimuth Angle":
            values[feature] = azimuth
        else:
            values[feature] = _numeric_input(
                environment,
                source,
                optional=feature in OPTIONAL_MODEL_FEATURES,
            )

    return pd.DataFrame(
        [[values[feature] for feature in MODEL_FEATURES]],
        columns=list(MODEL_FEATURES),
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

    Input values remain in their original units and are not scaled or
    imputed. Missing CLTYPE/AOT values are passed as NaN, matching the
    missing-value behavior present in the model training data.
    """
    features = _feature_row(environment)
    matrix = xgb.DMatrix(features, feature_names=list(MODEL_FEATURES))
    dni_model, dhi_model = _load_models()

    dni = _validate_prediction("DNI", dni_model.predict(matrix))
    dhi = _validate_prediction("DHI", dhi_model.predict(matrix))
    return dni, dhi
