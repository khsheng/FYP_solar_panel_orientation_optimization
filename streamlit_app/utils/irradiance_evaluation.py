"""Irradiance prediction model evaluation utilities.

Provides a fair, reproducible comparison of the trained XGBoost, Random
Forest, and ANN irradiance models on a shared test split of the same
dataset. DNI and DHI are evaluated separately; their metrics are never
aggregated into a single value.

No illustrative or hardcoded results are produced: every displayed metric
is computed from the trained model files against ground-truth values in the
shared held-out test split. Models that cannot be loaded are reported as
missing rather than fabricated.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from config import DATASET_DIR, IRRADIANCE_MODEL_DIR, DATASET_STEM

# Dataset used by the Streamlit prediction pages (config.DATASET_STEM /
# predict.SELECTED_DATASET_STEM). One shared dataset keeps the comparison
# fair: identical inputs, identical chronological test split, identical
# targets (DNI and DHI, evaluated separately).
IRRADIANCE_DATASET_STEM = DATASET_STEM
IRRADIANCE_DATASET_PATH = (
    DATASET_DIR / "processed" / "combined" / f"{IRRADIANCE_DATASET_STEM}.csv"
)

TEST_FRACTION = 0.2
EXCLUDED_COLUMNS = {"Datetime", "DNI", "DHI", "GHI"}

TARGETS = ("DNI", "DHI")

# joblib payloads store the fitted pipeline and the exact feature order it
# was trained with, so evaluation reuses the model's native schema.
MODEL_FILES = {
    "random_forest": ("random_forest_irradiance.joblib",),
    "ann": ("ann_irradiance.joblib",),
}

# XGBoost boosters are saved per target.
XGB_MODEL_FILES = {target: f"{target.lower()}_xgb.json" for target in TARGETS}


def regression_metrics(
    actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """Return MAE, RMSE, and R-squared for predictions versus ground truth.

    Mirrors the metric computation used by the irradiance training scripts
    (XGBooxt.py, random_forest.py, ANN.py) so results are comparable.
    """
    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    total_sum_of_squares = float(np.sum(np.square(actual - np.mean(actual))))
    r_squared = (
        float(1.0 - np.sum(np.square(errors)) / total_sum_of_squares)
        if total_sum_of_squares
        else float("nan")
    )
    return {"mae": mae, "rmse": rmse, "r2": r_squared}


def _load_test_split() -> tuple[pd.DataFrame, dict[str, np.ndarray], int]:
    """Load the shared dataset and return the chronological test split.

    The split mirrors the training scripts: the latest 20% of timestamps are
    held out for evaluation. Features exclude Datetime and the targets plus
    GHI (GHI is excluded during training because it leaks label information).
    """
    if not IRRADIANCE_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Irradiance evaluation dataset not found: {IRRADIANCE_DATASET_PATH}"
        )

    data = pd.read_csv(IRRADIANCE_DATASET_PATH)
    data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce", utc=True)
    if data["Datetime"].isna().any():
        raise ValueError("Evaluation dataset contains missing Datetime values.")
    if data["Datetime"].duplicated().any():
        raise ValueError("Evaluation dataset contains duplicate timestamps.")

    data = data.sort_values("Datetime", kind="stable").reset_index(drop=True)

    missing_targets = set(TARGETS) - set(data.columns)
    if missing_targets:
        raise ValueError(
            f"Evaluation dataset is missing target columns: {sorted(missing_targets)}"
        )

    feature_columns = [
        column for column in data.columns if column not in EXCLUDED_COLUMNS
    ]

    split_index = int(len(data) * (1.0 - TEST_FRACTION))
    if split_index < 1 or split_index >= len(data):
        raise ValueError(
            f"Need at least two rows to split the dataset; found {len(data)}."
        )

    test_features = data.iloc[split_index:][feature_columns].reset_index(drop=True)
    test_labels = {
        target: data.iloc[split_index:][target].to_numpy(dtype=np.float64)
        for target in TARGETS
    }
    return test_features, test_labels, len(test_features)


@lru_cache(maxsize=1)
def _load_xgb_models() -> dict[str, xgb.Booster]:
    """Load the DNI and DHI XGBoost boosters for the shared dataset."""
    model_dir = IRRADIANCE_MODEL_DIR / IRRADIANCE_DATASET_STEM
    models: dict[str, xgb.Booster] = {}
    for target in TARGETS:
        path = model_dir / XGB_MODEL_FILES[target]
        if not path.is_file():
            raise FileNotFoundError(f"XGBoost model not found: {path}")
        booster = xgb.Booster()
        booster.load_model(path)
        models[target] = booster
    return models


@lru_cache(maxsize=1)
def _load_xgb_preprocessors() -> dict[str, dict[str, Any]]:
    """Load the fitted DNI and DHI preprocessors saved with the boosters."""
    model_dir = IRRADIANCE_MODEL_DIR / IRRADIANCE_DATASET_STEM
    preprocessors: dict[str, dict[str, Any]] = {}
    for target in TARGETS:
        path = model_dir / f"{target.lower()}_preprocessor.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"XGBoost preprocessor not found: {path}")
        preprocessors[target] = joblib.load(path)
    return preprocessors


def _evaluate_xgboost(
    test_features: pd.DataFrame, test_labels: dict[str, np.ndarray]
) -> dict[str, dict[str, float] | None]:
    """Evaluate the XGBoost DNI/DHI boosters on the test split."""
    models = _load_xgb_models()
    preprocessors = _load_xgb_preprocessors()
    results: dict[str, dict[str, float] | None] = {}
    for target in TARGETS:
        booster = models[target]
        payload = preprocessors[target]
        feature_names = list(payload["feature_columns"])
        if booster.feature_names != feature_names:
            raise ValueError(
                f"{target} XGBoost feature order does not match its preprocessor."
            )
        missing_features = set(feature_names) - set(test_features.columns)
        if missing_features:
            raise ValueError(
                f"Evaluation data is missing {target} XGBoost features: "
                f"{sorted(missing_features)}"
            )
        raw_features = test_features[feature_names]
        transformed_features = payload["preprocessor"].transform(raw_features)
        matrix = xgb.DMatrix(
            transformed_features, feature_names=feature_names
        )
        predictions = np.asarray(booster.predict(matrix), dtype=np.float64)
        results[target] = regression_metrics(test_labels[target], predictions)
    return results


def _evaluate_sklearn_model(
    model_key: str,
    test_features: pd.DataFrame,
    test_labels: dict[str, np.ndarray],
) -> dict[str, dict[str, float] | None]:
    """Evaluate a joblib-serialised scikit-learn pipeline on the test split."""
    model_dir = IRRADIANCE_MODEL_DIR / IRRADIANCE_DATASET_STEM
    file_name = MODEL_FILES[model_key][0]
    path = model_dir / file_name
    if not path.is_file():
        return {target: None for target in TARGETS}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        payload = joblib.load(path)
    model = payload["model"]
    feature_columns = list(payload["feature_columns"])

    features = test_features[feature_columns]
    predictions = np.asarray(model.predict(features), dtype=np.float64)

    results: dict[str, dict[str, float] | None] = {}
    for index, target in enumerate(TARGETS):
        results[target] = regression_metrics(test_labels[target], predictions[:, index])
    return results


def evaluate_all_irradiance_models() -> dict[str, Any]:
    """Evaluate XGBoost, Random Forest, and ANN on the shared test split.

    Returns a dict with dataset/split metadata plus a per-model entry. Each
    model entry maps target ("DNI"/"DHI") to a metrics dict
    (``mae``/``rmse``/``r2``) or ``None`` when that model could not be
    loaded or evaluated. Missing models are reported as missing rather than
    fabricated.
    """
    test_features, test_labels, test_count = _load_test_split()

    results: dict[str, Any] = {
        "dataset": IRRADIANCE_DATASET_STEM,
        "dataset_path": str(IRRADIANCE_DATASET_PATH),
        "test_samples": test_count,
        "test_fraction": TEST_FRACTION,
        "targets": list(TARGETS),
    }

    for model_key, evaluator in (
        ("xgboost", lambda: _evaluate_xgboost(test_features, test_labels)),
        ("random_forest", lambda: _evaluate_sklearn_model(
            "random_forest", test_features, test_labels
        )),
        ("ann", lambda: _evaluate_sklearn_model("ann", test_features, test_labels)),
    ):
        try:
            results[model_key] = evaluator()
        except Exception:  # pragma: no cover - defensive, reported as missing
            results[model_key] = {target: None for target in TARGETS}

    return results
