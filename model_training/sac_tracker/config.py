"""Shared SAC tracker configuration and observation normalization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

is_withoutARP = True
SELECTED_DATASET_NAME: str = ""
if is_withoutARP:
    SELECTED_DATASET_NAME: str = "_withoutARP"

DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "combined"
    / f"orientation_optimisation{SELECTED_DATASET_NAME}_combined.csv"
)

# Directory searched for selectable SAC datasets (kept alongside the default).
DEFAULT_DATASET_DIR = DEFAULT_DATA_PATH.parent



# XGBoost irradiance models live under models/<source dataset stem>/.
DEFAULT_XGB_DATASET_STEM = f"irradiance_prediction{SELECTED_DATASET_NAME}_combined"
DEFAULT_DNI_MODEL_PATH = (
    PROJECT_ROOT
    / "model_training"
    / "irradiance_prediction"
    / "models"
    / DEFAULT_XGB_DATASET_STEM
    / "dni_xgb.json"
)


DEFAULT_DHI_MODEL_PATH = (
    PROJECT_ROOT
    / "model_training"
    / "irradiance_prediction"
    / "models"
    / DEFAULT_XGB_DATASET_STEM
    / "dhi_xgb.json"
)


# ---------------------------------------------------------------------------
# Hardcoded training selections (edit these values to change what is trained).
# Paths reuse the existing project configuration; the names are for display.
# ---------------------------------------------------------------------------
SELECTED_DATASET_PATH: Path = DEFAULT_DATA_PATH
SELECTED_DATASET_NAME: str = f"orientation_optimisation{SELECTED_DATASET_NAME}_combined.csv"
# Output artifacts are named after the selected dataset (e.g. sac_solar_tracker_<stem>).
SELECTED_DATASET_STEM: str = Path(SELECTED_DATASET_NAME).stem

SELECTED_DNI_MODEL_PATH: Path = DEFAULT_DNI_MODEL_PATH
SELECTED_DNI_MODEL_NAME: str = "dni_xgb.json"

SELECTED_DHI_MODEL_PATH: Path = DEFAULT_DHI_MODEL_PATH
SELECTED_DHI_MODEL_NAME: str = "dhi_xgb.json"


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "sac_tracker"
)

DEFAULT_START_TIME = time(10, 0)
DEFAULT_END_TIME = time(17, 0)
DEFAULT_TEST_FRACTION = 0.2
DEFAULT_TIMESTEPS = 100_000
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_BUFFER_SIZE = 10_000
DEFAULT_LEARNING_STARTS = 1_000
DEFAULT_BATCH_SIZE = 256
DEFAULT_TAU = 0.005
DEFAULT_GAMMA = 0.99
DEFAULT_SEED = 42
DEFAULT_DEVICE = "auto"
DEFAULT_PROGRESS_BAR = False
DEFAULT_DNI_COLUMN: str | None = None
DEFAULT_DHI_COLUMN: str | None = None
DEFAULT_GHI_COLUMN: str | None = None
DEFAULT_ALLOW_CLEAR_SKY_FALLBACK = False

DEFAULT_INTERVAL_MINUTES = 10
DEFAULT_INITIAL_AZIMUTH = 90.0
DEFAULT_INITIAL_TILT = 45.0
DEFAULT_AZIMUTH_MIN = 0.0
DEFAULT_AZIMUTH_MAX = 360.0
DEFAULT_TILT_MIN = 0.0
DEFAULT_TILT_MAX = 90.0
DEFAULT_MAX_AZIMUTH_CHANGE = 30.0
DEFAULT_MAX_TILT_CHANGE = 15.0
DEFAULT_GROUND_ALBEDO = 0.2
DEFAULT_REWARD_SCALE = 1.0
DEFAULT_PDC0_W = 240.0
DEFAULT_GAMMA_PDC = -0.0045
DEFAULT_REFERENCE_TEMPERATURE_C = 25.0
DEFAULT_NOCT_C = 45.0
DEFAULT_ROSS_IRRADIANCE_REFERENCE_W_M2 = 800.0


# ---------------------------------------------------------------------------
# Hyperparameter fine-tuning (Optuna, with a dependency-free random fallback).
# The search space is defined here so both the tuner and the trainer read the
# same source of truth. ``DEFAULT_TUNING_*`` control the tuning run itself;
# ``SAC_SEARCH_SPACE`` describes each tunable SAC hyperparameter's range.
# ---------------------------------------------------------------------------
DEFAULT_TUNING_TRIALS = 20
DEFAULT_TUNING_TOTAL_TIMESTEPS = 20_000
DEFAULT_TUNING_EVAL_FRACTION = 0.2
DEFAULT_TUNING_SEED = 42
DEFAULT_TUNING_DEVICE = "auto"
DEFAULT_TUNING_PROGRESS_BAR = False
DEFAULT_TUNING_NAME = "sac_tracker_tuning"
# Tuned hyperparameters are written here and picked up by train.py.
DEFAULT_TUNING_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "sac_tracker"
)
DEFAULT_TUNING_BEST_PARAMS_NAME = "sac_best_params.json"


# Each entry: name -> (low, high, scale) where scale is "log" or "linear".
# ``learning_rate`` and ``batch_size`` are sampled log-uniformly; the rest are
# sampled uniformly. ``net_arch`` is handled separately (categorical).
SAC_SEARCH_SPACE: dict[str, tuple[float, float, str]] = {
    "learning_rate": (1e-5, 1e-2, "log"),
    "gamma": (0.9, 0.9999, "linear"),
    "tau": (1e-4, 5e-2, "log"),
    "batch_size": (64, 512, "log"),
    "buffer_size": (5_000, 50_000, "log"),
    "learning_starts": (500, 5_000, "linear"),
    "train_freq": (1, 4, "linear"),
    "gradient_steps": (1, 4, "linear"),
}

# Candidate hidden-layer sizes for the MLP policy (sampled as a whole list).
SAC_NET_ARCH_CHOICES: tuple[tuple[int, ...], ...] = (
    (64, 64),
    (128, 128),
    (256, 256),
    (128, 256),
    (256, 128),
)


TIMEZONE = "Asia/Kuala_Lumpur"


STATE_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "cth_km": ("CTH", "CLTH", "cloud_top_height"),
    "cot": ("COT", "CLOT", "cloud_optical_thickness"),
    "cer": ("CER", "CLER_23", "cloud_effective_radius"),
    "cloud_type": ("CLTYPE", "Cloud Type", "cloud_type"),
    "aot": ("AOT", "aerosol_optical_thickness"),
    "pv_voltage": ("voltage", "PV Voltage", "pv_voltage"),
    "pv_current": ("current", "PV Current", "pv_current"),
    "pv_power": ("power", "PV Power", "pv_power"),
    "ambient_temperature": ("temp", "Temperature", "ambient_temperature"),
    "relative_humidity": ("hum", "Relative Humidity", "relative_humidity"),
    "ldr_north": ("ldr1", "LDR North", "ldr_north"),
    "ldr_south": ("ldr2", "LDR South", "ldr_south"),
    "ldr_east": ("ldr3", "LDR East", "ldr_east"),
    "ldr_west": ("ldr4", "LDR West", "ldr_west"),
    "solar_azimuth": ("Az sun", "Solar Azimuth", "solar_azimuth"),
    "solar_altitude": ("Alt sun", "Solar Altitude", "solar_altitude"),
}


IRRADIANCE_STATE_COLUMNS = ("irradiance_dni", "irradiance_dhi")


STATE_COLUMNS = (*STATE_COLUMN_ALIASES, *IRRADIANCE_STATE_COLUMNS)


# State columns that must be present in a dataset because they cannot be
# imputed without corrupting the environment physics / solar geometry.
REQUIRED_STATE_COLUMNS = ("solar_azimuth", "solar_altitude")

# Constant used to fill optional state columns that are entirely absent from a
# dataset. The fill is reported (never silent) and recorded in the metadata so
# the observation schema stays fixed at len(STATE_COLUMNS) exogenous values.
DEFAULT_MISSING_COLUMN_FILL = 0.0


PANEL_STATE_COLUMNS = ("panel_azimuth", "panel_tilt")


# Panel azimuth is encoded on the observation as (sin, cos) so that the 0/360
# degree wrap-around is continuous for the policy. Tilt remains a single
# min-max normalised value. These are the *encoded* observation features, in
# the exact order appended after the exogenous STATE_COLUMNS.
PANEL_AZIMUTH_ENCODING = "sin_cos"
PANEL_OBSERVATION_FEATURES = (
    "panel_azimuth_sin",
    "panel_azimuth_cos",
    "panel_tilt",
)


def wrap_azimuth_deg(azimuth: float) -> float:
    """Wrap an azimuth angle into the half-open interval [0, 360)."""
    return float(azimuth % 360.0)


def circular_azimuth_delta_deg(new_azimuth: float, old_azimuth: float) -> float:
    """Shortest signed angular difference ``new - old`` in degrees.

    The result lies in ``[-180, 180)`` so that crossing the 0/360 boundary is
    treated as a small movement (e.g. 359 -> 0 is ``+1`` and 0 -> 359 is
    ``-1``) rather than a large linear jump.
    """
    return float((new_azimuth - old_azimuth + 180.0) % 360.0 - 180.0)


def circular_azimuth_movement_deg(new_azimuth: float, old_azimuth: float) -> float:
    """Absolute circular azimuth travel in degrees (always non-negative)."""
    return abs(circular_azimuth_delta_deg(new_azimuth, old_azimuth))


IOT_STATE_COLUMNS = (
    "pv_voltage",
    "pv_current",
    "pv_power",
    "ambient_temperature",
    "relative_humidity",
    "ldr_north",
    "ldr_south",
    "ldr_east",
    "ldr_west",
)


CLEAR_SKY_COLUMN_ALIASES = {
    "dni": ("DNI clear", "Clearsky DNI", "clear_sky_dni"),
    "dhi": ("DHI clear", "Clearsky DHI", "clear_sky_dhi"),
    "ghi": ("GHI clear", "Clearsky GHI", "clear_sky_ghi"),
}


XGBOOST_FEATURE_ALIASES: dict[str, tuple[str, ...]] = {
    "temperature": ("Temperature", "temp", "ambient_temperature"),
    "clearsky dhi": ("Clearsky DHI", "DHI clear", "clear_sky_dhi"),
    "clearsky dni": ("Clearsky DNI", "DNI clear", "clear_sky_dni"),
    "clearsky ghi": ("Clearsky GHI", "GHI clear", "clear_sky_ghi"),
    "relative humidity": ("Relative Humidity", "hum", "relative_humidity"),
    "solar zenith angle": ("Solar Zenith Angle", "solar_zenith"),
    "solar azimuth angle": ("Solar Azimuth Angle", "Az sun", "solar_azimuth"),
    "clot": ("CLOT",),
    "clth": ("CLTH",),
    "cler_23": ("CLER_23",),
    "cltype": ("CLTYPE",),
}


@dataclass(frozen=True)
class TrackerConfig:
    """Mechanical, temporal, and PV module parameters."""

    interval_minutes: int = DEFAULT_INTERVAL_MINUTES
    initial_azimuth: float = DEFAULT_INITIAL_AZIMUTH
    initial_tilt: float = DEFAULT_INITIAL_TILT
    azimuth_min: float = DEFAULT_AZIMUTH_MIN
    azimuth_max: float = DEFAULT_AZIMUTH_MAX
    tilt_min: float = DEFAULT_TILT_MIN
    tilt_max: float = DEFAULT_TILT_MAX
    max_azimuth_change: float = DEFAULT_MAX_AZIMUTH_CHANGE
    max_tilt_change: float = DEFAULT_MAX_TILT_CHANGE
    ground_albedo: float = DEFAULT_GROUND_ALBEDO
    reward_scale: float = DEFAULT_REWARD_SCALE
    pdc0_w: float = DEFAULT_PDC0_W
    gamma_pdc: float = DEFAULT_GAMMA_PDC
    reference_temperature_c: float = DEFAULT_REFERENCE_TEMPERATURE_C
    noct_c: float = DEFAULT_NOCT_C
    # NOCT is measured at the standard 800 W/m2 reference irradiance.
    ross_irradiance_reference_w_m2: float = (
        DEFAULT_ROSS_IRRADIANCE_REFERENCE_W_M2
    )

    def validate(self) -> None:
        if self.interval_minutes <= 0:
            raise ValueError("interval_minutes must be positive.")
        if self.azimuth_min >= self.azimuth_max:
            raise ValueError("azimuth_min must be smaller than azimuth_max.")
        if self.tilt_min >= self.tilt_max:
            raise ValueError("tilt_min must be smaller than tilt_max.")
        if not self.azimuth_min <= self.initial_azimuth <= self.azimuth_max:
            raise ValueError("initial_azimuth is outside its mechanical limits.")
        if not self.tilt_min <= self.initial_tilt <= self.tilt_max:
            raise ValueError("initial_tilt is outside its mechanical limits.")
        if self.max_azimuth_change <= 0 or self.max_tilt_change <= 0:
            raise ValueError("Maximum action changes must be positive.")
        if self.reward_scale <= 0:
            raise ValueError("reward_scale must be positive.")
        if self.ross_irradiance_reference_w_m2 <= 0:
            raise ValueError("Ross irradiance reference must be positive.")


@dataclass(frozen=True)
class ObservationNormalizer:
    """Training-only median imputation and z-score normalization."""

    medians: np.ndarray
    means: np.ndarray
    standard_deviations: np.ndarray

    @classmethod
    def fit(cls, data: pd.DataFrame) -> "ObservationNormalizer":
        """Fit normalization statistics on training data.

        Missing values are expected to have been imputed upstream
        (see data_processing/combine.py impute_numeric_columns).
        Medians are retained as a safety fallback for transform().
        """
        values = data.loc[:, STATE_COLUMNS].to_numpy(dtype=np.float64)
        medians = np.nanmedian(values, axis=0)
        missing_columns = [
            STATE_COLUMNS[index]
            for index, value in enumerate(medians)
            if not np.isfinite(value)
        ]
        if missing_columns:
            raise ValueError(
                "Training data has no usable values for state columns: "
                f"{missing_columns}"
            )

        means = np.nanmean(values, axis=0)
        standard_deviations = np.nanstd(values, axis=0)
        standard_deviations[standard_deviations < 1e-8] = 1.0
        return cls(medians, means, standard_deviations)

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        filled = np.where(np.isnan(values), self.medians, values)
        return ((filled - self.means) / self.standard_deviations).astype(
            np.float32
        )

    def value_or_median(self, column: str, value: float) -> float:
        if np.isfinite(value):
            return float(value)
        return float(self.medians[STATE_COLUMNS.index(column)])

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "standard_deviations": self.standard_deviations.tolist(),
        }
