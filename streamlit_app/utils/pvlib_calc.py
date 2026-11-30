"""PVLib solar position and clear-sky irradiance calculations.

Wraps pvlib so the Streamlit app does not duplicate the calculation logic
found in data_processing/pvlib_data.py and model_training/sac_tracker/environment.py.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
import pvlib

from config import (
    SITE_ALTITUDE_M,
    SITE_LATITUDE,
    SITE_LONGITUDE,
    TIMEZONE,
)


@lru_cache(maxsize=1)
def _location() -> pvlib.location.Location:
    return pvlib.location.Location(
        latitude=SITE_LATITUDE,
        longitude=SITE_LONGITUDE,
        tz=TIMEZONE,
        altitude=SITE_ALTITUDE_M,
    )


def _localize_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(TIMEZONE)
    else:
        ts = ts.tz_convert(TIMEZONE)
    return ts


def calculate_solar_position_and_clearsky(datetime_value) -> dict:
    """Calculate solar position and clear-sky irradiance for a single datetime.

    Returns a dict with keys:
        solar_azimuth, solar_elevation, solar_zenith,
        clearsky_dni, clearsky_dhi, clearsky_ghi
    All angles in degrees; irradiance in W/m^2.
    """
    ts = _localize_timestamp(datetime_value)
    timestamps = pd.DatetimeIndex([ts])
    loc = _location()

    solar_position = loc.get_solarposition(timestamps)
    clear_sky = loc.get_clearsky(
        timestamps,
        model="ineichen",
        solar_position=solar_position,
    )

    row = solar_position.iloc[0]
    cs = clear_sky.iloc[0]

    solar_azimuth = float(row["azimuth"])
    solar_elevation = float(row["apparent_elevation"])
    solar_zenith = float(90.0 - solar_elevation)

    return {
        "solar_azimuth": solar_azimuth,
        "solar_elevation": solar_elevation,
        "solar_zenith": solar_zenith,
        "clearsky_dni": float(cs["dni"]),
        "clearsky_dhi": float(cs["dhi"]),
        "clearsky_ghi": float(cs["ghi"]),
    }


def calculate_solar_position_and_clearsky_series(
    timestamps: pd.Series,
) -> pd.DataFrame:
    """Vectorized solar position + clear-sky for a Series of timestamps.

    Returns a DataFrame indexed by the input with the same columns as
    calculate_solar_position_and_clearsky.
    """
    ts = pd.to_datetime(timestamps)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(TIMEZONE)
    else:
        ts = ts.dt.tz_convert(TIMEZONE)

    loc = _location()
    solar_position = loc.get_solarposition(ts)
    clear_sky = loc.get_clearsky(
        ts, model="ineichen", solar_position=solar_position
    )

    out = pd.DataFrame(index=ts)
    out["solar_azimuth"] = solar_position["azimuth"].to_numpy(dtype=float)
    out["solar_elevation"] = solar_position["apparent_elevation"].to_numpy(
        dtype=float
    )
    out["solar_zenith"] = (90.0 - out["solar_elevation"]).to_numpy(dtype=float)
    out["clearsky_dni"] = clear_sky["dni"].to_numpy(dtype=float)
    out["clearsky_dhi"] = clear_sky["dhi"].to_numpy(dtype=float)
    out["clearsky_ghi"] = clear_sky["ghi"].to_numpy(dtype=float)
    return out
