"""SAC training orchestration and executable entry point."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from . import config as settings
    from .data import (
        chronological_day_split,
        load_tracker_data,
        summarize_dataset,
    )
    from .environment import SolarTrackingEnv
    from .evaluation import evaluate_baselines, evaluate_sac, summarize_evaluation
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from model_training.sac_tracker import config as settings
    from model_training.sac_tracker.data import (
        chronological_day_split,
        load_tracker_data,
        summarize_dataset,
    )
    from model_training.sac_tracker.environment import SolarTrackingEnv
    from model_training.sac_tracker.evaluation import (
        evaluate_baselines,
        evaluate_sac,
        summarize_evaluation,
    )


def _load_stable_baselines() -> tuple[Any, Any]:
    try:
        from stable_baselines3 import SAC
        from stable_baselines3.common.env_checker import check_env
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "stable-baselines3 is required to train SAC. "
            "Install the packages in requirement.txt."
        ) from error
    return SAC, check_env


def _load_tuned_params() -> dict[str, Any] | None:
    """Return tuned hyperparameters from ``sac_best_params.json`` if present."""
    best_params_path = (
        settings.DEFAULT_TUNING_OUTPUT_DIR
        / settings.DEFAULT_TUNING_BEST_PARAMS_NAME
    )
    if not best_params_path.is_file():
        return None
    try:
        payload = json.loads(best_params_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    params = payload.get("best_params") or {}
    return params or None


def train_and_evaluate(
    data_path: Path,
    dni_model_path: Path | None,
    dhi_model_path: Path | None,
) -> None:
    """Execute data loading, SAC training, and holdout comparison.

    ``dni_model_path`` / ``dhi_model_path`` select which XGBoost irradiance
    models to use; ``None`` means that irradiance falls back to clear-sky.
    """
    config = settings.TrackerConfig()
    config.validate()
    data, resolved_columns = load_tracker_data(
        data_path,
        dni_model_path=dni_model_path,
        dhi_model_path=dhi_model_path,
        dni_column=settings.DEFAULT_DNI_COLUMN,
        dhi_column=settings.DEFAULT_DHI_COLUMN,
        ghi_column=settings.DEFAULT_GHI_COLUMN,
        allow_clear_sky_fallback=settings.DEFAULT_ALLOW_CLEAR_SKY_FALLBACK,
        start_time=settings.DEFAULT_START_TIME,
        end_time=settings.DEFAULT_END_TIME,
    )

    train_data, test_data = chronological_day_split(
        data, settings.DEFAULT_TEST_FRACTION
    )
    normalizer = settings.ObservationNormalizer.fit(train_data)

    random.seed(settings.DEFAULT_SEED)
    np.random.seed(settings.DEFAULT_SEED)
    train_environment = SolarTrackingEnv(train_data, normalizer, config)
    evaluation_environment = SolarTrackingEnv(test_data, normalizer, config)

    SAC, check_env = _load_stable_baselines()
    check_env(train_environment, warn=True)

    # Tuned hyperparameters (from tune.py) override the DEFAULT_* constants when
    # available; otherwise the defaults below are used.
    tuned = _load_tuned_params() or {}
    learning_rate = float(tuned.get("learning_rate", settings.DEFAULT_LEARNING_RATE))
    buffer_size = int(tuned.get("buffer_size", settings.DEFAULT_BUFFER_SIZE))
    learning_starts = int(
        tuned.get("learning_starts", settings.DEFAULT_LEARNING_STARTS)
    )
    batch_size = int(tuned.get("batch_size", settings.DEFAULT_BATCH_SIZE))
    tau = float(tuned.get("tau", settings.DEFAULT_TAU))
    gamma = float(tuned.get("gamma", settings.DEFAULT_GAMMA))
    train_freq = int(tuned.get("train_freq", 1))
    gradient_steps = int(tuned.get("gradient_steps", 1))
    net_arch = list(tuned.get("net_arch", [256, 256]))
    if tuned:
        print(f"Loaded tuned hyperparameters from {settings.DEFAULT_TUNING_BEST_PARAMS_NAME}")

    model = SAC(
        "MlpPolicy",
        train_environment,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=min(
            learning_starts,
            max(settings.DEFAULT_TIMESTEPS - 1, 0),
        ),
        batch_size=batch_size,
        tau=tau,
        gamma=gamma,
        train_freq=(train_freq, "step"),
        gradient_steps=gradient_steps,
        ent_coef="auto",
        policy_kwargs={"net_arch": net_arch},
        seed=settings.DEFAULT_SEED,
        device=settings.DEFAULT_DEVICE,
        verbose=1,
    )

    print(f"Dataset: {data_path}")
    print(
        f"Rows: {len(data):,} ({len(train_data):,} train, "
        f"{len(test_data):,} test)"
    )
    print(
        f"Dates: {train_data['date'].min()} to {test_data['date'].max()} "
        f"({train_data['date'].nunique()} train days, "
        f"{test_data['date'].nunique()} test days)"
    )
    observation_dimension = int(train_environment.observation_space.shape[0])
    print(
        f"Observation: {len(settings.STATE_COLUMNS)} exogenous + "
        f"{len(settings.PANEL_OBSERVATION_FEATURES)} panel "
        f"({settings.PANEL_AZIMUTH_ENCODING} azimuth) = "
        f"{observation_dimension} values"
    )
    print(
        f"Reward irradiance columns: DNI={resolved_columns['reward_dni']}, "
        f"DHI={resolved_columns['reward_dhi']}, "
        f"GHI={resolved_columns.get('reward_ghi', 'derived from DNI/DHI')}"
    )
    model.learn(
        total_timesteps=settings.DEFAULT_TIMESTEPS,
        progress_bar=settings.DEFAULT_PROGRESS_BAR,
    )

    settings.DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Train the sin/cos-encoded model separately; the previous (linear azimuth)
    # model and its metadata are preserved as a backup. Output names follow the
    # selected dataset so different datasets do not overwrite each other.
    model_path = (
        settings.DEFAULT_OUTPUT_DIR
        / f"sac_solar_tracker_{settings.SELECTED_DATASET_STEM}"
    )
    model.save(model_path)

    sac_trajectory = evaluate_sac(model, evaluation_environment)
    baseline_trajectories = evaluate_baselines(test_data, normalizer, config)
    trajectories = pd.concat(
        [sac_trajectory, baseline_trajectories], ignore_index=True
    )
    summary = summarize_evaluation(trajectories, config.interval_minutes)

    trajectory_path = (
        settings.DEFAULT_OUTPUT_DIR
        / f"evaluation_trajectories_{settings.SELECTED_DATASET_STEM}.csv"
    )
    metrics_path = (
        settings.DEFAULT_OUTPUT_DIR
        / f"evaluation_metrics_{settings.SELECTED_DATASET_STEM}.csv"
    )
    metadata_path = (
        settings.DEFAULT_OUTPUT_DIR
        / f"training_metadata_{settings.SELECTED_DATASET_STEM}.json"
    )
    trajectories.to_csv(trajectory_path, index=False)
    summary.to_csv(metrics_path, index=False)
    metadata = {
        "data_path": str(data_path.resolve()),
        "dni_model_path": (
            str(dni_model_path.resolve()) if dni_model_path is not None else None
        ),
        "dhi_model_path": (
            str(dhi_model_path.resolve()) if dhi_model_path is not None else None
        ),
        "irradiance_source": resolved_columns.get("irradiance_source"),
        "state_columns": list(settings.STATE_COLUMNS),
        "panel_state_columns": list(settings.PANEL_STATE_COLUMNS),
        "panel_azimuth_encoding": settings.PANEL_AZIMUTH_ENCODING,
        "panel_observation_features": list(
            settings.PANEL_OBSERVATION_FEATURES
        ),
        "observation_dimension": observation_dimension,
        "resolved_input_columns": resolved_columns,
        "tracker_config": asdict(config),
        "normalizer": normalizer.to_dict(),
        "state_missing_fractions": {
            column: float(fraction)
            for column, fraction in data.loc[
                :, settings.STATE_COLUMNS
            ].isna().mean().items()
        },
        "train_start": train_data["timestamp"].iloc[0].isoformat(),
        "train_end": train_data["timestamp"].iloc[-1].isoformat(),
        "test_start": test_data["timestamp"].iloc[0].isoformat(),
        "test_end": test_data["timestamp"].iloc[-1].isoformat(),
        "sac_hyperparameters": {
            "timesteps": settings.DEFAULT_TIMESTEPS,
            "learning_rate": learning_rate,
            "buffer_size": buffer_size,
            "learning_starts": learning_starts,
            "batch_size": batch_size,
            "tau": tau,
            "gamma": gamma,
            "train_freq": train_freq,
            "gradient_steps": gradient_steps,
            "net_arch": net_arch,
            "seed": settings.DEFAULT_SEED,
            "tuned": bool(tuned),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nEvaluation metrics")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved SAC model: {model_path}.zip")
    print(f"Saved trajectories: {trajectory_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved metadata: {metadata_path}")


def select_dataset() -> Path:
    """Return the hardcoded dataset path (see SELECTED_DATASET_* constants)."""
    print(
        "Dataset: "
        f"{settings.SELECTED_DATASET_NAME} ({settings.SELECTED_DATASET_PATH})"
    )
    return settings.SELECTED_DATASET_PATH


def select_xgb_models() -> tuple[Path, Path]:
    """Return the hardcoded ``(dni_model_path, dhi_model_path)``.

    Both models are always used; edit the SELECTED_*_MODEL_* constants above to
    change them.
    """
    print(
        "DNI model: "
        f"{settings.SELECTED_DNI_MODEL_NAME} ({settings.SELECTED_DNI_MODEL_PATH})"
    )
    print(
        "DHI model: "
        f"{settings.SELECTED_DHI_MODEL_NAME} ({settings.SELECTED_DHI_MODEL_PATH})"
    )
    return settings.SELECTED_DNI_MODEL_PATH, settings.SELECTED_DHI_MODEL_PATH


def main() -> None:
    if settings.DEFAULT_TIMESTEPS <= 0:
        raise ValueError("timesteps must be positive.")

    data_path = select_dataset()
    dni_model_path, dhi_model_path = select_xgb_models()

    for label, model_path in (
        ("DNI", dni_model_path),
        ("DHI", dhi_model_path),
    ):
        if model_path is not None and not model_path.is_file():
            raise FileNotFoundError(
                f"Selected {label} XGBoost model not found: {model_path}"
            )

    # Pre-flight column inspection so missing required features are reported
    # before any training begins.
    summary = summarize_dataset(
        data_path,
        dni_model_path=dni_model_path,
        dhi_model_path=dhi_model_path,
    )
    print("\nDataset column inspection:")
    print(f"  Columns: {len(summary['columns'])}")
    if summary["missing_required_columns"]:
        raise ValueError(
            "Selected dataset is missing required state columns that cannot "
            f"be imputed: {summary['missing_required_columns']}. "
            f"Available columns: {summary['columns']}. "
            "Pick a dataset that contains them."
        )
    if summary["imputed_optional_columns"]:
        print(
            "  Optional columns imputed with "
            f"{settings.DEFAULT_MISSING_COLUMN_FILL}: "
            f"{summary['imputed_optional_columns']}"
        )
    for label, info in summary["xgboost"].items():
        missing = info.get("missing_features") or []
        if missing:
            print(
                f"  {label.upper()} XGBoost features passed as NaN: {missing}"
            )
    if not summary["has_clear_sky_fallback"]:
        print(
            "  Note: dataset has no clear-sky fallback columns; selecting a "
            "single XGBoost model is not supported for this dataset."
        )

    train_and_evaluate(data_path, dni_model_path, dhi_model_path)


if __name__ == "__main__":
    main()
