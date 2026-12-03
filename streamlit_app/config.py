"""Streamlit application configuration and path constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- Site / PVLib configuration (mirrors testing.py and pvlib_data.py) ---
TIMEZONE = "Asia/Kuala_Lumpur"
SITE_LATITUDE = 2.450000762939453
SITE_LONGITUDE = 102.69999694824219
SITE_ALTITUDE_M = 0.0

is_withoutARP = False
SELECTED_DATASET_NAME: str = ""
if is_withoutARP:
    SELECTED_DATASET_NAME: str = "_withoutARP"

# --- Dataset paths ---
DATASET_DIR = PROJECT_ROOT / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
COMBINED_DIR = PROCESSED_DIR / "combined"
PVLIB_DATA_PATH = PROCESSED_DIR / "pvlib_data.csv"
COMBINED_CSV_PATH = (
    COMBINED_DIR / f"orientation_optimisation{SELECTED_DATASET_NAME}_combined.csv"
)

# --- Model paths ---
MODEL_TRAINING_DIR = PROJECT_ROOT / "model_training"
IRRADIANCE_MODEL_DIR = (
    MODEL_TRAINING_DIR / "irradiance_prediction" / "models"
)
# Models are grouped by their source dataset stem.
DATASET_STEM = f"irradiance_prediction{SELECTED_DATASET_NAME}_combined"
DNI_XGB_PATH = IRRADIANCE_MODEL_DIR / DATASET_STEM / "dni_xgb.json"
DHI_XGB_PATH = IRRADIANCE_MODEL_DIR / DATASET_STEM / "dhi_xgb.json"
RF_MODEL_PATH = IRRADIANCE_MODEL_DIR / DATASET_STEM / "random_forest_irradiance.joblib"
ANN_MODEL_PATH = IRRADIANCE_MODEL_DIR / DATASET_STEM / "ann_irradiance.joblib"

SAC_MODEL_DIR = MODEL_TRAINING_DIR / "models" / "sac_tracker"
# Sin/cos azimuth-encoded SAC model (trained separately). The previous
# linear-azimuth model (sac_solar_tracker.zip) is kept as a backup. Output
# names follow the dataset stem used by sac_tracker/train.py.
SAC_DATASET_STEM = f"orientation_optimisation{SELECTED_DATASET_NAME}_combined"


def _sac_artifact_paths(suffix: str) -> dict[str, Path]:
    return {
        "model": SAC_MODEL_DIR / f"sac_solar_tracker_{SAC_DATASET_STEM}.zip",
        "metadata": SAC_MODEL_DIR
        / f"training_metadata_{SAC_DATASET_STEM}{suffix}.json",
        "trajectories": SAC_MODEL_DIR
        / f"evaluation_trajectories_{SAC_DATASET_STEM}{suffix}.csv",
        "metrics": SAC_MODEL_DIR
        / f"evaluation_metrics_{SAC_DATASET_STEM}{suffix}.csv",
    }


_sincos_artifacts = _sac_artifact_paths("_sincos")
_legacy_artifacts = _sac_artifact_paths("")
if all(path.is_file() for path in _sincos_artifacts.values()):
    _active_sac_artifacts = _sincos_artifacts
elif all(path.is_file() for path in _legacy_artifacts.values()):
    _active_sac_artifacts = _legacy_artifacts
else:
    _active_sac_artifacts = _sincos_artifacts

SAC_MODEL_PATH = _active_sac_artifacts["model"]
SAC_METADATA_PATH = _active_sac_artifacts["metadata"]
EVAL_TRAJECTORIES_PATH = _active_sac_artifacts["trajectories"]
EVAL_METRICS_PATH = _active_sac_artifacts["metrics"]

# --- Tracker config defaults (from sac_tracker.config) ---
DEFAULT_INITIAL_AZIMUTH = 90.0
DEFAULT_INITIAL_TILT = 45.0
AZIMUTH_MIN = 0.0
AZIMUTH_MAX = 360.0
TILT_MIN = 0.0
TILT_MAX = 90.0

# --- XGBoost model feature order (exact, from predict.py MODEL_FEATURES) ---
# With ARP: includes AOT. Without ARP: excludes AOT (imputed as NaN at inference).
if is_withoutARP:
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
    )
else:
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

# RF / ANN model feature order (same 12 features as XGB for withoutARP, 13 for withARP)
RF_ANN_FEATURE_ORDER = XGB_FEATURE_ORDER

# SAC observation schema (exact order, from config.STATE_COLUMNS + PANEL_STATE_COLUMNS).
# With ARP: 20 exogenous values (includes AOT). Without ARP: 19 exogenous (AOT as NaN placeholder).
# At inference the panel azimuth is encoded as (sin, cos) so the model consumes:
#   - withARP: 21 values (19 exogenous + sin/cos azimuth + tilt)
#   - withoutARP: 20 values (18 exogenous + sin/cos azimuth + tilt)
if is_withoutARP:
    SAC_OBSERVATION_ORDER = (
        "cth_km",
        "cot",
        "cer",
        "cloud_type",
        "aot",  # Placeholder NaN - normalizer fills with training median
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
else:
    SAC_OBSERVATION_ORDER = (
        "cth_km",
        "cot",
        "cer",
        "cloud_type",
        "aot",  # Actual AOT value from dataset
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
    "irradiance_prediction": "3. Irradiance Prediction",
    "sac_optimisation": "4. Solar Panel Orientation Optimisation",
    "performance_evaluation": "5. Performance Evaluation",
}

IRRADIANCE_MODELS = {
    "xgboost": "XGBoost (dni_xgb.json / dhi_xgb.json)",
    "random_forest": "Random Forest",
    "ann": "Artificial Neural Network",
}
