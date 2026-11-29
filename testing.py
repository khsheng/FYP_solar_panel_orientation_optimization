
from pathlib import Path

import pandas as pd

TIMEZONE = "Asia/Kuala_Lumpur"

# Change these to match your dataset.
CSV_PATH = Path(r"C:\FYP\coding\dataset\processed\combined\experiment_CLP_2026_combined.csv")
TARGET_DATE = "2026-06-16"

START_TIME = "10:00"
END_TIME = "17:00"
INTERVAL_MINUTES = 10


def check_one_day(
    csv_path: Path,
    target_date: str,
) -> None:

    data = pd.read_csv(csv_path)

    # Parse timestamps.
    data["timestamp"] = pd.to_datetime(
        data["Datetime"],
        errors="coerce",
    )

    if data["timestamp"].isna().any():
        print(
            "WARNING:",
            data["timestamp"].isna().sum(),
            "invalid timestamps found.",
        )

    data = data.dropna(subset=["timestamp"]).copy()

    # Ensure timestamps use Malaysia local time.
    if data["timestamp"].dt.tz is None:
        data["timestamp"] = data["timestamp"].dt.tz_localize(
            TIMEZONE
        )
    else:
        data["timestamp"] = data["timestamp"].dt.tz_convert(
            TIMEZONE
        )

    # Select the requested day.
    target = pd.Timestamp(target_date).date()

    day_data = data[
        data["timestamp"].dt.date == target
    ].copy()

    day_data = day_data.sort_values("timestamp")

    # Generate expected timestamps.
    day_start = pd.Timestamp(
        f"{target_date} {START_TIME}",
        tz=TIMEZONE,
    )

    day_end = pd.Timestamp(
        f"{target_date} {END_TIME}",
        tz=TIMEZONE,
    )

    expected = pd.date_range(
        start=day_start,
        end=day_end,
        freq=f"{INTERVAL_MINUTES}min",
    )

    actual = pd.DatetimeIndex(day_data["timestamp"])

    # Identify missing and unexpected timestamps.
    missing = expected.difference(actual)
    unexpected = actual.difference(expected)

    duplicates = day_data[
        day_data["timestamp"].duplicated(keep=False)
    ]

    # Calculate actual time intervals.
    intervals = day_data["timestamp"].diff().dropna()

    print("\n========== DAILY DATA DIAGNOSTIC ==========")
    print(f"Date: {target_date}")
    print(f"CSV: {csv_path}")

    print("\n--- Observation Summary ---")
    print(f"Expected observations: {len(expected)}")
    print(f"Actual observations:   {len(actual)}")
    print(f"Missing observations:  {len(missing)}")
    print(f"Unexpected timestamps: {len(unexpected)}")
    print(f"Duplicate rows:        {len(duplicates)}")

    print("\n--- Missing Timestamps ---")
    if len(missing):
        for timestamp in missing:
            print(timestamp)
    else:
        print("None")

    print("\n--- Unexpected Timestamps ---")
    if len(unexpected):
        for timestamp in unexpected:
            print(timestamp)
    else:
        print("None")

    print("\n--- Duplicate Timestamps ---")
    if len(duplicates):
        print(duplicates["timestamp"].to_string(index=False))
    else:
        print("None")

    print("\n--- Actual Time Intervals ---")
    print(intervals.value_counts().to_string())

    print("\n--- Actual Daily Data ---")
    print(
        day_data[
            ["timestamp"]
        ].to_string(index=False)
    )

    print("\n--- Final Result ---")

    if (
        actual.equals(expected)
        and len(duplicates) == 0
    ):
        print("COMPLETE: All 43 timestamps are present.")
    else:
        print("INCOMPLETE: Timestamp validation failed.")

    print("===========================================\n")


if __name__ == "__main__":
    check_one_day(CSV_PATH, TARGET_DATE)
