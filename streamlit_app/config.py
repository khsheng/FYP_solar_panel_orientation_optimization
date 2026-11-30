"""Streamlit application configuration and path constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- Site / PVLib configuration (mirrors testing.py and pvlib_data.py) ---
TIMEZONE = "Asia/Kuala_Lumpur"
SITE_LATITUDE = 2.450000762939453
SITE_LONGITUDE = 102.69999694824219
SITE_ALTITUDE_M = 0.0

# --- Dataset paths ---
DATASET_DIR = PROJECT_ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
COMBINED_DIR = PROCESSED_DIR / "combined"
PVLIB_DATA_PATH = PROCESSED_DIR / "pvlib_data.csv"
COMBINED_CSV_PATH = (
    COMBINED_DIR / "experiment_CLP_2026_combined.csv"
)

# --- Model paths ---
MODEL_TRAINING_DIR = PROJECT_ROOT / "model_training"
IRRADIANCE_MODEL_DIR = (
    MODEL_TRAINING_DIR / "irradiance_prediction" / "models"
)
DNI_XGB_PATH = IRRADIANCE_MODEL_DIR / "dni_xgb.json"
DHI_XGB_PATH = IRRADIANCE_MODEL_DIR / "dhi_xgb.json"
RF_MODEL_PATH = IRRADIANCE_MODEL_DIR / "random_forest_irradiance.joblib"
ANN_MODEL_PATH = IRRADIANCE_MODEL_DIR / "ann_irradiance.joblib"

SAC_MODEL_DIR = MODEL_TRAINING_DIR / "models" / "sac_tracker"
# Sin/cos azimuth-encoded SAC model (trained separately). The previous
# linear-azimuth model (sac_solar_tracker.zip) is kept as a backup.
SAC_MODEL_PATH = SAC_MODEL_DIR / "sac_solar_tracker_sincos.zip"
SAC_METADATA_PATH = SAC_MODEL_DIR / "training_metadata_sincos.json"

# --- Evaluation results ---
EVAL_TRAJECTORIES_PATH = SAC_MODEL_DIR / "evaluation_trajectories_sincos.csv"
EVAL_METRICS_PATH = SAC_MODEL_DIR / "evaluation_metrics_sincos.csv"

# --- Tracker config defaults (from sac_tracker.config) ---
DEFAULT_INITIAL_AZIMUTH = 90.0
DEFAULT_INITIAL_TILT = 45.0
AZIMUTH_MIN = 0.0
AZIMUTH_MAX = 360.0
TILT_MIN = 0.0
TILT_MAX = 90.0

# --- XGBoost model feature order (exact, from predict.py MODEL_FEATURES) ---
XGB_FEATURE_ORDER = (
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

# RF / ANN model feature order (same 12 features as XGB)
RF_ANN_FEATURE_ORDER = XGB_FEATURE_ORDER

# SAC observation schema (exact order, from config.STATE_COLUMNS + PANEL_STATE_COLUMNS).
# This is the RAW physical input order (20 values). At inference the panel
# azimuth is encoded as (sin, cos) before being fed to the model, so the model
# itself consumes 21 values: 18 exogenous + sin(azimuth) + cos(azimuth) + tilt.
SAC_OBSERVATION_ORDER = (
    "cth_km",
    "cot",
    "cer",
    "cloud_type",
    "aot",
    "pv_voltage",
    "pv_current",
    "pv_power",
    "ambient_temperature",
    "relative_humidity",
    "ldr_north",
    "ldr_south",
    "ldr_east",
    "ldr_west",
    "solar_azimuth",
    "solar_altitude",
    "irradiance_dni",
    "irradiance_dhi",
    "panel_azimuth",
    "panel_tilt",
)

# Irradiance state columns predicted by XGB and fed into SAC observation
IRRADIANCE_STATE_COLUMNS = ("irradiance_dni", "irradiance_dhi")

# --- Page titles ---
PAGES = {
    "dashboard": "1. Dashboard",
    "environmental_data": "2. Environmental Data",
    "sac_optimisation": "3. Solar Panel Orientation Optimisation",
    "irradiance_prediction": "4. Irradiance Prediction",
    "performance_evaluation": "5. Performance Evaluation",
}

IRRADIANCE_MODELS = {
    "xgboost": "XGBoost (dni_xgb.json / dhi_xgb.json)",
    "random_forest": "Random Forest",
    "ann": "Artificial Neural Network",
}
