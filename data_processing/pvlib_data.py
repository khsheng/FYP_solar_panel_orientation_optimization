"""Generate solar position and clear-sky irradiance data with pvlib."""

from pathlib import Path

import numpy as np
import pandas as pd
import pvlib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "dataset" / "processed" / "pvlib_data.csv"
TIMEZONE = "Asia/Kuala_Lumpur"
SITE_LATITUDE = 2.450000762939453
SITE_LONGITUDE = 102.69999694824219
SITE_ALTITUDE_M = 0.0
START = "2026-06-01 00:00:00"
END = "2026-07-31 23:50:00"
INTERVAL = "10min"


def generate_pvlib_data() -> Path:
    """Calculate Malaysia-local solar and clear-sky data for June-July 2026."""
    timestamps = pd.date_range(
        start=START,
        end=END,
        freq=INTERVAL,
        tz=TIMEZONE,
    )
    location = pvlib.location.Location(
        latitude=SITE_LATITUDE,
        longitude=SITE_LONGITUDE,
        tz=TIMEZONE,
        altitude=SITE_ALTITUDE_M,
    )
    solar_position = location.get_solarposition(timestamps)
    clear_sky = location.get_clearsky(
        timestamps,
        model="ineichen",
        solar_position=solar_position,
    )

    data = pd.DataFrame(
        {
            "Datetime": timestamps,
            "Az sun": solar_position["azimuth"].to_numpy(),
            "Alt sun": solar_position["apparent_elevation"].to_numpy(),
            "DNI clear": clear_sky["dni"].to_numpy(),
            "DHI clear": clear_sky["dhi"].to_numpy(),
            "GHI clear": clear_sky["ghi"].to_numpy(),
        }
    )
    calculated_values = data.drop(columns="Datetime").to_numpy(dtype=np.float64)
    if not np.isfinite(calculated_values).all():
        raise ValueError("pvlib produced missing or infinite values.")
    irradiance_columns = ["DNI clear", "DHI clear", "GHI clear"]
    if (data[irradiance_columns] < 0).any().any():
        raise ValueError("pvlib produced negative clear-sky irradiance.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(data):,} rows: {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    generate_pvlib_data()