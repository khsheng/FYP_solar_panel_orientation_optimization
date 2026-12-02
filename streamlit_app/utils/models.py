"""Model loading and inference for SAC and irradiance prediction.

Caches model loading so models are not reloaded on every Streamlit rerun.
No training is performed here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from stable_baselines3 import SAC

from config import (
    ANN_MODEL_PATH,
    DHI_XGB_PATH,
    DNI_XGB_PATH,
    RF_ANN_FEATURE_ORDER,
    RF_MODEL_PATH,
    SAC_MODEL_PATH,
    SAC_OBSERVATION_ORDER,
    TILT_MAX,
    TILT_MIN,
    XGB_FEATURE_ORDER,
)
from utils.normalizer import ObservationNormalizer
from utils.pvlib_calc import calculate_solar_position_and_clearsky


# ---------------------------------------------------------------------------
# SAC model + normalizer
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_sac_model():
    """Load the trained SAC model (cached)."""
    return SAC.load(str(SAC_MODEL_PATH))


@lru_cache(maxsize=1)
def load_sac_normalizer() -> ObservationNormalizer:
    """Load the SAC observation normalizer from training metadata (cached)."""
    return ObservationNormalizer.from_metadata()


def predict_sac_action(
    observation_raw: np.ndarray,
) -> Tuple[float, float]:
    """Run the SAC policy deterministically on a raw observation.

    The raw observation is 20 values: 18 exogenous state columns followed by
    panel_azimuth and panel_tilt. The exogenous part is z-score normalised
    (median imputation) via ObservationNormalizer. The panel azimuth is encoded
    as ``(sin, cos)`` and tilt is min-max normalised to ``[-1, 1]``, mirroring
    ``_normalized_panel_state`` in environment.py, so the model consumes 21
    values.

    Returns (delta_azimuth, delta_tilt) in degrees.
    """
    normalizer = load_sac_normalizer()
    model = load_sac_model()

    raw = np.asarray(observation_raw, dtype=np.float64).reshape(-1)
    if raw.shape[0] != len(SAC_OBSERVATION_ORDER):
        raise ValueError(
            f"Observation length mismatch: expected {len(SAC_OBSERVATION_ORDER)}, "
            f"got {raw.shape[0]}."
        )

    exogenous_raw = raw[:18].reshape(1, -1)
    exogenous_norm = normalizer.transform(exogenous_raw)

    azimuth = float(raw[18])
    tilt = float(raw[19])
    azimuth_radians = np.deg2rad(azimuth)
    tilt_state = 2 * (tilt - TILT_MIN) / (TILT_MAX - TILT_MIN) - 1
    panel_norm = np.array(
        [[np.sin(azimuth_radians), np.cos(azimuth_radians), tilt_state]],
        dtype=np.float32,
    )

    obs_normalized = np.concatenate((exogenous_norm, panel_norm), axis=1).astype(np.float32)
    action, _ = model.predict(obs_normalized, deterministic=True)
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    return float(action[0]), float(action[1])


# ---------------------------------------------------------------------------
# XGBoost irradiance models
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_xgb_models() -> Tuple[xgb.Booster, xgb.Booster]:
    """Load DNI and DHI XGBoost boosters (cached)."""
    dni_model = xgb.Booster()
    dni_model.load_model(str(DNI_XGB_PATH))
    dhi_model = xgb.Booster()
    dhi_model.load_model(str(DHI_XGB_PATH))
    return dni_model, dhi_model


@lru_cache(maxsize=1)
def load_xgb_preprocessors() -> Tuple[dict, dict]:
    """Load the fitted XGBoost preprocessors saved alongside each model."""
    dni_path = DNI_XGB_PATH.parent / "dni_preprocessor.joblib"
    dhi_path = DHI_XGB_PATH.parent / "dhi_preprocessor.joblib"
    if not dni_path.is_file():
        raise FileNotFoundError(f"XGBoost preprocessor not found: {dni_path}")
    if not dhi_path.is_file():
        raise FileNotFoundError(f"XGBoost preprocessor not found: {dhi_path}")
    dni_payload = joblib.load(str(dni_path))
    dhi_payload = joblib.load(str(dhi_path))
    return dni_payload, dhi_payload


def _build_xgb_feature_row(
    temperature: float,
    relative_humidity: float,
    clot: float,
    clth: float,
    cer_23: float,
    cltype: float,
    clearsky_dhi: float,
    clearsky_dni: float,
    clearsky_ghi: float,
    solar_zenith_angle: float,
    solar_azimuth_angle: float,
    feature_columns: list[str],
    aot: float | None = None,
) -> pd.DataFrame:
    """Build a single-row DataFrame in the exact XGB MODEL_FEATURES order.

    solar_zenith_angle is computed by the caller as 90 - solar_elevation
    (users never enter it directly).
    """
    values = [
        temperature,
        clearsky_dhi,
        clearsky_dni,
        clearsky_ghi,
        relative_humidity,
        solar_zenith_angle,
        solar_azimuth_angle,
        clot,
        clth,
        cer_23,
        cltype,
    ]
    if "AOT" in feature_columns:
        values.append(aot if aot is not None else float("nan"))
    return pd.DataFrame(
        [values], columns=feature_columns, dtype=np.float64
    )


def predict_xgb_dni_dhi(
    temperature: float,
    relative_humidity: float,
    clot: float,
    clth: float,
    cer_23: float,
    cltype: float,
    clearsky_dhi: float,
    clearsky_dni: float,
    clearsky_ghi: float,
    solar_zenith_angle: float,
    solar_azimuth_angle: float,
    aot: float = float("nan"),
) -> Tuple[float, float]:
    """Predict DNI and DHI with the XGBoost models.

    Features are imputed and standardized using the same preprocessing
    pipeline fit during training (SimpleImputer + StandardScaler) before
    being passed to the XGBoost boosters.
    """
    dni_payload, dhi_payload = load_xgb_preprocessors()
    dni_model, dhi_model = load_xgb_models()

    dni_feature_columns = dni_payload["feature_columns"]
    dhi_feature_columns = dhi_payload["feature_columns"]

    dni_features = _build_xgb_feature_row(
        temperature,
        relative_humidity,
        clot,
        clth,
        cer_23,
        cltype,
        clearsky_dhi,
        clearsky_dni,
        clearsky_ghi,
        solar_zenith_angle,
        solar_azimuth_angle,
        dni_feature_columns,
        aot,
    )
    dhi_features = _build_xgb_feature_row(
        temperature,
        relative_humidity,
        clot,
        clth,
        cer_23,
        cltype,
        clearsky_dhi,
        clearsky_dni,
        clearsky_ghi,
        solar_zenith_angle,
        solar_azimuth_angle,
        dhi_feature_columns,
        aot,
    )

    dni_preprocessed = dni_payload["preprocessor"].transform(dni_features)
    dhi_preprocessed = dhi_payload["preprocessor"].transform(dhi_features)

    dni_matrix = xgb.DMatrix(
        dni_preprocessed, feature_names=dni_feature_columns
    )
    dhi_matrix = xgb.DMatrix(
        dhi_preprocessed, feature_names=dhi_feature_columns
    )
    dni = float(dni_model.predict(dni_matrix)[0])
    dhi = float(dhi_model.predict(dhi_matrix)[0])
    return max(dni, 0.0), max(dhi, 0.0)


# ---------------------------------------------------------------------------
# Random Forest / ANN irradiance models
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_rf_model():
    """Load the Random Forest irradiance model dict (cached)."""
    return joblib.load(str(RF_MODEL_PATH))


@lru_cache(maxsize=1)
def load_ann_model():
    """Load the ANN irradiance model dict (cached)."""
    return joblib.load(str(ANN_MODEL_PATH))


def _build_rf_ann_feature_row(
    temperature: float,
    relative_humidity: float,
    clot: float,
    clth: float,
    cer_23: float,
    cltype: float,
    clearsky_dhi: float,
    clearsky_dni: float,
    clearsky_ghi: float,
    solar_zenith_angle: float,
    solar_azimuth_angle: float,
    aot: float,
) -> pd.DataFrame:
    """Build a single-row DataFrame in RF/ANN feature_columns order."""
    values = [
        temperature,
        clearsky_dhi,
        clearsky_dni,
        clearsky_ghi,
        relative_humidity,
        solar_zenith_angle,
        solar_azimuth_angle,
        clot,
        clth,
        cer_23,
        cltype,
    ]
    if "AOT" in RF_ANN_FEATURE_ORDER:
        values.append(aot)
    return pd.DataFrame([values], columns=list(RF_ANN_FEATURE_ORDER), dtype=np.float64)


def predict_rf_ann_dni_dhi(
    model_name: str,
    temperature: float,
    relative_humidity: float,
    clot: float,
    clth: float,
    cer_23: float,
    cltype: float,
    clearsky_dhi: float,
    clearsky_dni: float,
    clearsky_ghi: float,
    solar_zenith_angle: float,
    solar_azimuth_angle: float,
    aot: float = float("nan"),
) -> Tuple[float, float]:
    """Predict DNI and DHI with Random Forest or ANN.

    model_name: "random_forest" or "ann"
    """
    if model_name == "random_forest":
        model_dict = load_rf_model()
    else:
        model_dict = load_ann_model()

    model = model_dict["model"]
    features = _build_rf_ann_feature_row(
        temperature,
        relative_humidity,
        clot,
        clth,
        cer_23,
        cltype,
        clearsky_dhi,
        clearsky_dni,
        clearsky_ghi,
        solar_zenith_angle,
        solar_azimuth_angle,
        aot,
    )
    prediction = model.predict(features)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if prediction.size != 2:
        raise ValueError(f"{model_name} model must return exactly 2 predictions (DNI, DHI)")
    dni = float(prediction[0])
    dhi = float(prediction[1])
    return max(dni, 0.0), max(dhi, 0.0)


def predict_irradiance_dni_dhi(
    model_name: str,
    temperature: float,
    relative_humidity: float,
    clot: float,
    clth: float,
    cer_23: float,
    cltype: float,
    clearsky_dhi: float,
    clearsky_dni: float,
    clearsky_ghi: float,
    solar_zenith_angle: float,
    solar_azimuth_angle: float,
    aot: float = float("nan"),
) -> Tuple[float, float]:
    """Predict DNI and DHI using the selected irradiance model."""
    if model_name == "xgboost":
        return predict_xgb_dni_dhi(
            temperature, relative_humidity, clot, clth, cer_23, cltype,
            clearsky_dhi, clearsky_dni, clearsky_ghi,
            solar_zenith_angle, solar_azimuth_angle, aot,
        )
    return predict_rf_ann_dni_dhi(
        model_name, temperature, relative_humidity, clot, clth, cer_23, cltype,
        clearsky_dhi, clearsky_dni, clearsky_ghi,
        solar_zenith_angle, solar_azimuth_angle, aot,
    )
