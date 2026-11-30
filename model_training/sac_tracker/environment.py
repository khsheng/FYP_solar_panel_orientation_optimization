"""Solar tracking Gymnasium environment and PV calculations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError:  # Keep data utilities importable without RL extras.
    gym = None
    spaces = None

from .config import (
    PANEL_OBSERVATION_FEATURES,
    STATE_COLUMNS,
    ObservationNormalizer,
    TrackerConfig,
    circular_azimuth_delta_deg,
    circular_azimuth_movement_deg,
    wrap_azimuth_deg,
)
from .data import daily_episodes


def _require_gymnasium() -> None:
    if gym is None or spaces is None:
        raise ModuleNotFoundError(
            "gymnasium is required for the SAC environment. "
            "Install the packages in requirement.txt."
        )


def _load_pvlib() -> Any:
    try:
        import pvlib
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "pvlib is required to calculate GTI. "
            "Install the packages in requirement.txt."
        ) from error
    return pvlib


def _normalized_panel_state(
    azimuth: float, tilt: float, config: TrackerConfig
) -> np.ndarray:
    """Encode the panel state for the observation.

    Azimuth is encoded as ``(sin, cos)`` so the 0/360 degree discontinuity is
    continuous for the policy, while tilt is min-max normalised to ``[-1, 1]``.
    The returned order matches ``PANEL_OBSERVATION_FEATURES``:
    ``(sin_azimuth, cos_azimuth, tilt)``.
    """
    azimuth_radians = np.deg2rad(azimuth)
    azimuth_sin = np.sin(azimuth_radians)
    azimuth_cos = np.cos(azimuth_radians)
    tilt_state = 2 * (tilt - config.tilt_min) / (
        config.tilt_max - config.tilt_min
    ) - 1
    return np.array([azimuth_sin, azimuth_cos, tilt_state], dtype=np.float32)


def calculate_poa_components(
    row: pd.Series,
    panel_azimuth: float,
    panel_tilt: float,
    config: TrackerConfig,
) -> dict[str, float]:
    """Calculate GB, GD, GR, and GTI with pvlib's isotropic model."""
    pvlib = _load_pvlib()
    solar_altitude = float(np.clip(row["solar_altitude"], 0.0, 90.0))
    solar_zenith = 90.0 - solar_altitude
    dni = max(float(row["_dni"]), 0.0)
    dhi = max(float(row["_dhi"]), 0.0)
    ghi_value = float(row["_ghi"])
    if not np.isfinite(ghi_value):
        horizontal_projection = max(np.sin(np.deg2rad(solar_altitude)), 0.0)
        ghi_value = dni * horizontal_projection + dhi
    ghi = max(ghi_value, 0.0)

    irradiance = pvlib.irradiance.get_total_irradiance(
        surface_tilt=float(panel_tilt),
        surface_azimuth=float(panel_azimuth),
        solar_zenith=solar_zenith,
        solar_azimuth=float(row["solar_azimuth"]),
        dni=dni,
        ghi=ghi,
        dhi=dhi,
        albedo=config.ground_albedo,
        model="isotropic",
    )
    beam = max(float(irradiance["poa_direct"]), 0.0)
    sky_diffuse = max(float(irradiance["poa_sky_diffuse"]), 0.0)
    ground_reflected = max(float(irradiance["poa_ground_diffuse"]), 0.0)
    return {
        "beam_w_m2": beam,
        "sky_diffuse_w_m2": sky_diffuse,
        "ground_reflected_w_m2": ground_reflected,
        "gti_w_m2": beam + sky_diffuse + ground_reflected,
        "dni_w_m2": dni,
        "dhi_w_m2": dhi,
        "ghi_w_m2": ghi,
    }


def calculate_pv_output(
    gti_w_m2: float, ambient_temperature_c: float, config: TrackerConfig
) -> tuple[float, float]:
    """Return Ross cell temperature and PVWatts DC power."""
    pvlib = _load_pvlib()

    cell_temperature = pvlib.temperature.ross(
        poa_global=gti_w_m2,
        temp_air=ambient_temperature_c,
        noct=config.noct_c,
    )

    dc_power = pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=gti_w_m2,
        temp_cell=cell_temperature,
        pdc0=config.pdc0_w,
        gamma_pdc=config.gamma_pdc,
        temp_ref=config.reference_temperature_c,
    )

    return float(cell_temperature), max(float(dc_power), 0.0)


GymBase = gym.Env if gym is not None else object


class SolarTrackingEnv(GymBase):
    """Daily, continuous-action environment for a dual-axis PV tracker."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: pd.DataFrame,
        normalizer: ObservationNormalizer,
        config: TrackerConfig,
    ) -> None:
        _require_gymnasium()
        super().__init__()
        config.validate()
        self.data = data.reset_index(drop=True)
        self.normalizer = normalizer
        self.config = config
        self.episodes = daily_episodes(self.data)
        self.action_space = spaces.Box(
            low=np.array(
                [-config.max_azimuth_change, -config.max_tilt_change],
                dtype=np.float32,
            ),
            high=np.array(
                [config.max_azimuth_change, config.max_tilt_change],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(STATE_COLUMNS) + len(PANEL_OBSERVATION_FEATURES),),
            dtype=np.float32,
        )
        self._episode_index = 0
        self._episode_rows = self.episodes[0]
        self._cursor = 0
        self._panel_azimuth = config.initial_azimuth
        self._panel_tilt = config.initial_tilt

    def _observation(self) -> np.ndarray:
        position = min(self._cursor, len(self._episode_rows) - 1)
        row_index = int(self._episode_rows[position])
        row = self.data.iloc[row_index]
        exogenous = self.normalizer.transform(
            row.loc[list(STATE_COLUMNS)].to_numpy(dtype=np.float64)
        )
        panel_state = _normalized_panel_state(
            self._panel_azimuth, self._panel_tilt, self.config
        )
        return np.concatenate((exogenous, panel_state)).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options is not None and "episode_index" in options:
            episode_index = int(options["episode_index"])
            if not 0 <= episode_index < len(self.episodes):
                raise IndexError(f"Invalid episode index: {episode_index}")
            self._episode_index = episode_index
        else:
            self._episode_index = int(self.np_random.integers(len(self.episodes)))
        self._episode_rows = self.episodes[self._episode_index]
        self._cursor = 0
        self._panel_azimuth = self.config.initial_azimuth
        self._panel_tilt = self.config.initial_tilt
        return self._observation(), {"episode_index": self._episode_index}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError(f"Expected a finite action with shape (2,), got {action}.")
        action = np.clip(action, self.action_space.low, self.action_space.high)

        previous_azimuth = self._panel_azimuth
        previous_tilt = self._panel_tilt
        # Azimuth is circular: crossing 360/0 wraps instead of clipping so the
        # mechanical range [0, 360) behaves as a full rotation.
        self._panel_azimuth = wrap_azimuth_deg(previous_azimuth + float(action[0]))
        self._panel_tilt = float(
            np.clip(
                previous_tilt + float(action[1]),
                self.config.tilt_min,
                self.config.tilt_max,
            )
        )
        azimuth_movement = circular_azimuth_movement_deg(
            self._panel_azimuth, previous_azimuth
        )
        tilt_movement = abs(self._panel_tilt - previous_tilt)

        row_index = int(self._episode_rows[self._cursor])
        row = self.data.iloc[row_index]
        poa = calculate_poa_components(
            row, self._panel_azimuth, self._panel_tilt, self.config
        )
        ambient_temperature = self.normalizer.value_or_median(
            "ambient_temperature", float(row["ambient_temperature"])
        )
        cell_temperature, dc_power = calculate_pv_output(
            poa["gti_w_m2"], ambient_temperature, self.config
        )

        reward = poa["gti_w_m2"] * self.config.reward_scale
        info: dict[str, Any] = {
            "timestamp": row["timestamp"].isoformat(),
            "date": str(row["date"]),
            "panel_azimuth_deg": self._panel_azimuth,
            "panel_tilt_deg": self._panel_tilt,
            "delta_azimuth_deg": circular_azimuth_delta_deg(
                self._panel_azimuth, previous_azimuth
            ),
            "delta_tilt_deg": self._panel_tilt - previous_tilt,
            "azimuth_movement_deg": azimuth_movement,
            "tilt_movement_deg": tilt_movement,
            "total_movement_deg": azimuth_movement + tilt_movement,
            **poa,
            "ambient_temperature_c": ambient_temperature,
            "cell_temperature_c": cell_temperature,
            "dc_power_w": dc_power,
            "raw_reward_gti": poa["gti_w_m2"],
        }

        self._cursor += 1
        terminated = self._cursor >= len(self._episode_rows)
        return self._observation(), float(reward), terminated, False, info
