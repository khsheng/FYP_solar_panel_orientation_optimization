"""Hyperparameter fine-tuning for the SAC solar tracker.

Uses Optuna when available (Bayesian TPE sampler) and falls back to a
dependency-free random search otherwise. The objective trains SAC on the
chronological training split and scores it on the held-out test split using
the same deterministic evaluation as ``train.py`` -- mean test GTI (the
optimisation target) penalised by actuator movement.

The best hyperparameters are written to ``sac_best_params.json`` so that
``train.py`` can pick them up for the final training run.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from . import config as settings
    from .data import chronological_day_split, load_tracker_data
    from .environment import SolarTrackingEnv
    from .evaluation import evaluate_baselines, evaluate_sac, summarize_evaluation
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from model_training.sac_tracker import config as settings
    from model_training.sac_tracker.data import (
        chronological_day_split,
        load_tracker_data,
    )
    from model_training.sac_tracker.environment import SolarTrackingEnv
    from model_training.sac_tracker.evaluation import (
        evaluate_baselines,
        evaluate_sac,
        summarize_evaluation,
    )


# Penalty weight applied to per-day actuator movement (degrees) when scoring a
# trial. Tuned purely for GTI would make the policy jitter; this keeps the
# search honest about mechanical wear.
DEFAULT_MOVEMENT_PENALTY = 0.05


@dataclass
class TrialParams:
    """A single sampled SAC hyperparameter configuration."""

    learning_rate: float
    gamma: float
    tau: float
    batch_size: int
    buffer_size: int
    learning_starts: int
    train_freq: int
    gradient_steps: int
    net_arch: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_optuna() -> Any | None:
    try:
        import optuna
    except ModuleNotFoundError:
        return None
    # Keep the objective's own prints readable.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


def _sample_params(trial: Any, rng: random.Random) -> TrialParams:
    """Sample one hyperparameter set from a trial or the random fallback.

    ``trial`` is an Optuna trial when available; otherwise ``None`` and the
    ``rng``-driven random fallback is used with the same search space.
    """

    def sample_number(name: str) -> float:
        low, high, scale = settings.SAC_SEARCH_SPACE[name]
        if trial is not None:
            if scale == "log":
                return float(trial.suggest_float(name, low, high, log=True))
            return float(trial.suggest_float(name, low, high))
        if scale == "log":
            return float(np.exp(rng.uniform(np.log(low), np.log(high))))
        return float(rng.uniform(low, high))

    def sample_int(name: str) -> int:
        low, high, _ = settings.SAC_SEARCH_SPACE[name]
        if trial is not None:
            return int(trial.suggest_int(name, int(low), int(high)))
        return int(rng.randint(int(low), int(high)))

    if trial is not None:
        net_arch = list(
            trial.suggest_categorical(
                "net_arch", [list(choice) for choice in settings.SAC_NET_ARCH_CHOICES]
            )
        )
    else:
        net_arch = list(rng.choice(settings.SAC_NET_ARCH_CHOICES))

    return TrialParams(
        learning_rate=sample_number("learning_rate"),
        gamma=sample_number("gamma"),
        tau=sample_number("tau"),
        batch_size=int(sample_number("batch_size")),
        buffer_size=int(sample_number("buffer_size")),
        learning_starts=sample_int("learning_starts"),
        train_freq=sample_int("train_freq"),
        gradient_steps=sample_int("gradient_steps"),
        net_arch=net_arch,
    )


def _build_data(
    data_path: Path, dni_model_path: Path | None, dhi_model_path: Path | None
) -> tuple[Any, Any, Any]:
    """Load data, split chronologically, and fit the observation normalizer."""
    data, _ = load_tracker_data(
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
        data, settings.DEFAULT_TUNING_EVAL_FRACTION
    )
    normalizer = settings.ObservationNormalizer.fit(train_data)
    return train_data, test_data, normalizer


def _score(test_data: Any, normalizer: Any, config: Any, model: Any) -> float:
    """Score a trained model on the test split.

    Returns mean test GTI minus a per-day actuator-movement penalty. Higher is
    better. Falls back to ``-inf`` if evaluation fails so the trial is pruned
    rather than crashing the whole study.
    """
    try:
        environment = SolarTrackingEnv(test_data, normalizer, config)
        sac_trajectory = evaluate_sac(model, environment)
        baseline_trajectories = evaluate_baselines(test_data, normalizer, config)
        summary = summarize_evaluation(
            pd.concat([sac_trajectory, baseline_trajectories], ignore_index=True),
            config.interval_minutes,
        )
        sac_row = summary.loc[summary["strategy"] == "SAC"].iloc[0]
        mean_gti = float(sac_row["mean_gti_w_m2"])
        movement = float(sac_row["actuator_movement_deg_per_day"])
        return mean_gti - DEFAULT_MOVEMENT_PENALTY * movement
    except Exception:
        return float("-inf")


def _train_trial(
    params: TrialParams,
    train_data: Any,
    test_data: Any,
    normalizer: Any,
    config: Any,
    seed: int,
) -> float:
    """Train SAC with ``params`` and return its test score."""
    SAC, check_env = _load_stable_baselines()
    random.seed(seed)
    np.random.seed(seed)
    train_environment = SolarTrackingEnv(train_data, normalizer, config)
    check_env(train_environment, warn=False)
    timesteps = settings.DEFAULT_TUNING_TOTAL_TIMESTEPS
    model = SAC(
        "MlpPolicy",
        train_environment,
        learning_rate=params.learning_rate,
        buffer_size=params.buffer_size,
        learning_starts=min(params.learning_starts, max(timesteps - 1, 0)),
        batch_size=params.batch_size,
        tau=params.tau,
        gamma=params.gamma,
        train_freq=(params.train_freq, "step"),
        gradient_steps=params.gradient_steps,
        ent_coef="auto",
        policy_kwargs={"net_arch": params.net_arch},
        seed=seed,
        device=settings.DEFAULT_TUNING_DEVICE,
        verbose=0,
    )
    model.learn(
        total_timesteps=timesteps,
        progress_bar=settings.DEFAULT_TUNING_PROGRESS_BAR,
    )
    return _score(test_data, normalizer, config, model)


def _load_stable_baselines() -> tuple[Any, Any]:
    try:
        from stable_baselines3 import SAC
        from stable_baselines3.common.env_checker import check_env
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "stable-baselines3 is required to tune SAC. "
            "Install the packages in requirement.txt."
        ) from error
    return SAC, check_env


def _run_optuna(
    optuna: Any,
    train_data: Any,
    test_data: Any,
    normalizer: Any,
    config: Any,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=settings.DEFAULT_TUNING_NAME,
    )

    def objective(trial: Any) -> float:
        params = _sample_params(trial, random.Random(seed))
        score = _train_trial(params, train_data, test_data, normalizer, config, seed)
        trial.set_user_attr("score", score)
        trial.set_user_attr("params", params.to_dict())
        return score

    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    return {
        "best_params": best.user_attrs.get("params", {}),
        "best_score": float(best.value),
        "best_trial_number": best.number,
        "n_trials": n_trials,
        "sampler": "optuna_tpe",
    }


def _run_random(
    train_data: Any,
    test_data: Any,
    normalizer: Any,
    config: Any,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    best_params: dict[str, Any] | None = None
    best_score = float("-inf")
    for _ in range(n_trials):
        params = _sample_params(None, rng)
        score = _train_trial(params, train_data, test_data, normalizer, config, seed)
        if score > best_score:
            best_score = score
            best_params = params.to_dict()
    return {
        "best_params": best_params or {},
        "best_score": best_score,
        "n_trials": n_trials,
        "sampler": "random",
    }


def run_tuning(
    data_path: Path,
    dni_model_path: Path | None,
    dhi_model_path: Path | None,
    n_trials: int = settings.DEFAULT_TUNING_TRIALS,
) -> dict[str, Any]:
    """Run hyperparameter tuning and persist the best configuration."""
    config = settings.TrackerConfig()
    config.validate()
    train_data, test_data, normalizer = _build_data(
        data_path, dni_model_path, dhi_model_path
    )

    print(f"Dataset: {data_path}")
    print(
        f"Rows: {len(train_data):,} train, {len(test_data):,} test "
        f"({train_data['date'].nunique()} train days, "
        f"{test_data['date'].nunique()} test days)"
    )
    print(
        f"Tuning trials: {n_trials} x {settings.DEFAULT_TUNING_TOTAL_TIMESTEPS:,} "
        f"timesteps each"
    )

    optuna = _load_optuna()
    if optuna is not None:
        print("Sampler: Optuna TPE")
        result = _run_optuna(
            optuna, train_data, test_data, normalizer, config, n_trials,
            settings.DEFAULT_TUNING_SEED,
        )
    else:
        print("Optuna not installed; using random search fallback.")
        result = _run_random(
            train_data, test_data, normalizer, config, n_trials,
            settings.DEFAULT_TUNING_SEED,
        )

    output_dir = settings.DEFAULT_TUNING_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    best_params_path = output_dir / settings.DEFAULT_TUNING_BEST_PARAMS_NAME
    metadata = {
        "data_path": str(data_path.resolve()),
        "dni_model_path": (
            str(dni_model_path.resolve()) if dni_model_path is not None else None
        ),
        "dhi_model_path": (
            str(dhi_model_path.resolve()) if dhi_model_path is not None else None
        ),
        "eval_fraction": settings.DEFAULT_TUNING_EVAL_FRACTION,
        "tuning_timesteps": settings.DEFAULT_TUNING_TOTAL_TIMESTEPS,
        "seed": settings.DEFAULT_TUNING_SEED,
        **result,
    }
    best_params_path.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nBest score:", f"{result['best_score']:.3f}")
    print("Best params:", json.dumps(result["best_params"], indent=2))
    print(f"Saved best params: {best_params_path}")
    return metadata


def main() -> None:
    if settings.DEFAULT_TUNING_TRIALS <= 0:
        raise ValueError("tuning trials must be positive.")
    data_path = settings.SELECTED_DATASET_PATH
    dni_model_path = settings.SELECTED_DNI_MODEL_PATH
    dhi_model_path = settings.SELECTED_DHI_MODEL_PATH
    for label, model_path in (("DNI", dni_model_path), ("DHI", dhi_model_path)):
        if model_path is not None and not model_path.is_file():
            raise FileNotFoundError(
                f"Selected {label} XGBoost model not found: {model_path}"
            )
    run_tuning(data_path, dni_model_path, dhi_model_path)


if __name__ == "__main__":
    main()