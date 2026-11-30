
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pvlib


PROJECT_ROOT = Path(__file__).resolve().parent
TIMEZONE = "Asia/Kuala_Lumpur"

SITE_LATITUDE = 2.450000762939453
SITE_LONGITUDE = 102.69999694824219
SITE_ALTITUDE_M = 0.0

CSV_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "combined"
    / "experiment_CLP_2026_combined.csv"
)


def plot_solar_azimuth(csv_path: Path) -> Path:
    """Calculate and plot raw solar azimuth directly from pvlib."""

    data = pd.read_csv(csv_path)

    # Check required columns.
    required_columns = {"Datetime"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing_columns)}"
        )

    # Parse timestamps.
    data["Datetime"] = pd.to_datetime(
        data["Datetime"],
        errors="coerce",
    )

    if data["Datetime"].dt.tz is None:
        data["Datetime"] = data["Datetime"].dt.tz_localize(TIMEZONE)
    else:
        data["Datetime"] = data["Datetime"].dt.tz_convert(TIMEZONE)

    # Remove invalid timestamps.
    invalid_rows = data["Datetime"].isna()

    if invalid_rows.any():
        print(
            f"Skipping {int(invalid_rows.sum())} rows "
            "with invalid timestamps."
        )
        data = data.loc[~invalid_rows]

    data = data.sort_values("Datetime", kind="stable")

    if data.empty:
        raise ValueError(
            "No valid timestamps available to calculate solar position."
        )

    # Initialize PVLib location.
    location = pvlib.location.Location(
        latitude=SITE_LATITUDE,
        longitude=SITE_LONGITUDE,
        tz=TIMEZONE,
        altitude=SITE_ALTITUDE_M,
    )

    # Calculate solar position directly using PVLib.
    solar_position = location.get_solarposition(
        data["Datetime"]
    )

    # Use raw PVLib solar azimuth (0°–360°).
    data["Solar azimuth"] = solar_position["azimuth"].to_numpy()

    # Create plot.
    figure, axis = plt.subplots(figsize=(12, 6))

    # Plot each day separately.
    for _, day_data in data.groupby(
        data["Datetime"].dt.date,
        sort=True,
    ):
        local_minutes = (
            day_data["Datetime"].dt.hour * 60
            + day_data["Datetime"].dt.minute
        )

        solar_azimuth = day_data["Solar azimuth"].to_numpy(
            dtype=float
        )

        axis.plot(
            local_minutes,
            solar_azimuth,
            color="tab:blue",
            linewidth=1.5,
            alpha=0.25,
        )

    # Configure chart.
    axis.set(
        title="Daily Solar Azimuth by Local Time",
        xlabel="Local time",
        ylabel="Solar azimuth (degrees)",
        ylim=(0, 360),
    )

    # Configure X-axis hourly ticks.
    first_hour = int(data["Datetime"].dt.hour.min())
    last_hour = int(data["Datetime"].dt.hour.max())

    tick_minutes = list(
        range(first_hour * 60, (last_hour + 1) * 60, 60)
    )

    axis.set_xticks(
        tick_minutes,
        [
            f"{minute // 60:02}:00"
            for minute in tick_minutes
        ],
    )

    axis.set_xlim(
        int(data["Datetime"].dt.hour.min()) * 60
        + int(data["Datetime"].dt.minute.min()),
        int(data["Datetime"].dt.hour.max()) * 60
        + int(data["Datetime"].dt.minute.max()),
    )

    axis.grid(True, alpha=0.3)

    figure.tight_layout()

    # Save chart.
    output_path = PROJECT_ROOT / "solar_azimuth_line_chart.png"

    figure.savefig(
        output_path,
        dpi=150,
    )

    print(f"Saved solar azimuth chart: {output_path}")

    plt.show()

    return output_path


if __name__ == "__main__":
    plot_solar_azimuth(CSV_PATH)
