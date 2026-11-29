"""Check the combined datasets for CSV values parsed as missing by pandas."""

from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "combined"
    / "experiment_CLP_2026_combined.csv",
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "combined"
    / "NSRDB_CLP_2016_2020_combined.csv",
)


def check_missing_values(path: Path) -> bool:
    """Print per-column missing counts and return whether any were found."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    missing_by_column = data.isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0]
    missing_count = int(missing_by_column.sum())

    print(f"\n{path.name}")
    print(f"Rows: {len(data):,}; columns: {len(data.columns):,}")
    print(f"Missing cells: {missing_count:,}")
    if missing_by_column.empty:
        print("No missing values found.")
        return False

    print("Missing values by column:")
    for column, count in missing_by_column.items():
        print(f"  {column}: {int(count):,}")
    return True


def main() -> int:
    """Check both configured datasets; return nonzero if either has missing cells."""
    results = [check_missing_values(path) for path in DATASETS]
    has_missing_values = any(results)
    return 1 if has_missing_values else 0


if __name__ == "__main__":
    sys.exit(main())
