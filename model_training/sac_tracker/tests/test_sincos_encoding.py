"""Tests for sin/cos panel-azimuth encoding and circular azimuth movement.

Covers the SAC observation layout (dimension + feature order), the (sin, cos)
azimuth encoding, and the circular wrap-around movement calculations for the
boundary cases 359 -> 0, 0 -> 359 and 355 -> 5.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_training.sac_tracker.config import (
    PANEL_AZIMUTH_ENCODING,
    PANEL_OBSERVATION_FEATURES,
    STATE_COLUMNS,
    ObservationNormalizer,
    TrackerConfig,
    circular_azimuth_delta_deg,
    circular_azimuth_movement_deg,
    wrap_azimuth_deg,
)
from model_training.sac_tracker.environment import (
    SolarTrackingEnv,
    _normalized_panel_state,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _make_config(**overrides: float) -> TrackerConfig:
    defaults = dict(
        initial_azimuth=90.0,
        initial_tilt=45.0,
        azimuth_min=0.0,
        azimuth_max=360.0,
        tilt_min=0.0,
        tilt_max=90.0,
        max_azimuth_change=30.0,
        max_tilt_change=15.0,
    )
    defaults.update(overrides)
    config = TrackerConfig(**defaults)
    config.validate()
    return config


def _make_data() -> pd.DataFrame:
    """Two-day synthetic dataset with every column the environment touches."""
    rows = []
    for day in ("2026-06-01", "2026-06-02"):
        for hour in (10, 11, 12):
            timestamp = pd.Timestamp(f"{day} {hour:02d}:00:00").tz_localize(
                "Asia/Kuala_Lumpur"
            )
            record = {"timestamp": timestamp, "date": timestamp.date()}
            for column in STATE_COLUMNS:
                record[column] = 1.0
            record["solar_altitude"] = 45.0
            record["solar_azimuth"] = 120.0
            record["_dni"] = 500.0
            record["_dhi"] = 100.0
            record["_ghi"] = 600.0
            rows.append(record)
    return pd.DataFrame(rows)


def _make_env(config: TrackerConfig) -> SolarTrackingEnv:
    data = _make_data()
    normalizer = ObservationNormalizer.fit(data)
    return SolarTrackingEnv(data, normalizer, config)


# ---------------------------------------------------------------------------
# Circular azimuth helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "new, old, expected_delta",
    [
        (0.0, 359.0, 1.0),    # 359 -> 0 is a small +1 step
        (359.0, 0.0, -1.0),   # 0 -> 359 is a small -1 step
        (5.0, 355.0, 10.0),   # 355 -> 5 is a +10 step
        (355.0, 5.0, -10.0),
        (10.0, 350.0, 20.0),
        # Exact antipodes fall on the -180 edge of the [-180, 180) range.
        (180.0, 0.0, -180.0),
        (0.0, 180.0, -180.0),
    ],
)
def test_circular_azimuth_delta(new, old, expected_delta):
    assert circular_azimuth_delta_deg(new, old) == pytest.approx(expected_delta)


@pytest.mark.parametrize(
    "new, old",
    [(180.0, 0.0), (0.0, 180.0)],
)
def test_circular_azimuth_delta_antipode_magnitude(new, old):
    # The sign at exactly 180 degrees is ambiguous; the magnitude is 180.
    assert abs(circular_azimuth_delta_deg(new, old)) == pytest.approx(180.0)


@pytest.mark.parametrize(
    "new, old, expected_movement",
    [
        (0.0, 359.0, 1.0),
        (359.0, 0.0, 1.0),
        (5.0, 355.0, 10.0),
        (355.0, 5.0, 10.0),
        (360.0, 0.0, 0.0),
    ],
)
def test_circular_azimuth_movement(new, old, expected_movement):
    assert circular_azimuth_movement_deg(new, old) == pytest.approx(
        expected_movement
    )


@pytest.mark.parametrize(
    "angle, expected",
    [(0.0, 0.0), (360.0, 0.0), (361.0, 1.0), (-1.0, 359.0), (725.0, 5.0)],
)
def test_wrap_azimuth(angle, expected):
    assert wrap_azimuth_deg(angle) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Sin/cos encoding
# ---------------------------------------------------------------------------


def test_panel_azimuth_encoding_constant():
    assert PANEL_AZIMUTH_ENCODING == "sin_cos"
    assert PANEL_OBSERVATION_FEATURES == (
        "panel_azimuth_sin",
        "panel_azimuth_cos",
        "panel_tilt",
    )


@pytest.mark.parametrize(
    "azimuth, expected_sin, expected_cos",
    [
        (0.0, 0.0, 1.0),
        (90.0, 1.0, 0.0),
        (180.0, 0.0, -1.0),
        (270.0, -1.0, 0.0),
        (360.0, 0.0, 1.0),
    ],
)
def test_normalized_panel_state_sincos(azimuth, expected_sin, expected_cos):
    config = _make_config()
    state = _normalized_panel_state(azimuth, 45.0, config)
    assert state.shape == (3,)
    assert state[0] == pytest.approx(expected_sin, abs=1e-6)
    assert state[1] == pytest.approx(expected_cos, abs=1e-6)
    # tilt 45 within [0, 90] maps to the midpoint 0.
    assert state[2] == pytest.approx(0.0, abs=1e-6)


def test_encoding_is_continuous_across_wrap():
    config = _make_config()
    zero = _normalized_panel_state(0.0, 45.0, config)
    full = _normalized_panel_state(360.0, 45.0, config)
    near = _normalized_panel_state(359.0, 45.0, config)
    # 0 and 360 are identical, and 359 is close to 0 (no discontinuity).
    assert np.allclose(zero, full, atol=1e-6)
    assert np.allclose(zero, near, atol=0.02)


# ---------------------------------------------------------------------------
# Observation dimension and feature order
# ---------------------------------------------------------------------------


def test_observation_dimension_matches_encoded_features():
    config = _make_config()
    env = _make_env(config)
    expected = len(STATE_COLUMNS) + len(PANEL_OBSERVATION_FEATURES)
    assert env.observation_space.shape == (expected,)
    observation, _ = env.reset(options={"episode_index": 0})
    assert observation.shape == (expected,)
    # Sanity: the encoded dimension is 21 (18 exogenous + 3 panel), not assumed.
    assert expected == 21


def test_observation_feature_order():
    config = _make_config(initial_azimuth=90.0, initial_tilt=45.0)
    env = _make_env(config)
    data = env.data
    normalizer = env.normalizer
    observation, _ = env.reset(options={"episode_index": 0})

    row = data.iloc[0]
    expected_exogenous = normalizer.transform(
        row.loc[list(STATE_COLUMNS)].to_numpy(dtype=np.float64)
    )
    assert np.allclose(observation[: len(STATE_COLUMNS)], expected_exogenous)

    expected_panel = _normalized_panel_state(90.0, 45.0, config)
    assert np.allclose(
        observation[len(STATE_COLUMNS):], expected_panel
    )
    # Explicit order check: sin(90)=1, cos(90)=0, tilt(45)=0.
    assert observation[-3] == pytest.approx(1.0, abs=1e-6)
    assert observation[-2] == pytest.approx(0.0, abs=1e-6)
    assert observation[-1] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Environment step: circular azimuth wrap-around
# ---------------------------------------------------------------------------


def _step_azimuth(initial: float, action_azimuth: float) -> tuple[float, float]:
    config = _make_config(initial_azimuth=initial)
    env = _make_env(config)
    env.reset(options={"episode_index": 0})
    _, _, _, _, info = env.step(
        np.array([action_azimuth, 0.0], dtype=np.float32)
    )
    return float(info["panel_azimuth_deg"]), float(
        info["azimuth_movement_deg"]
    )


def test_step_wrap_359_to_0():
    azimuth, movement = _step_azimuth(359.0, 1.0)
    assert azimuth == pytest.approx(0.0)
    assert movement == pytest.approx(1.0)


def test_step_wrap_0_to_359():
    azimuth, movement = _step_azimuth(0.0, -1.0)
    assert azimuth == pytest.approx(359.0)
    assert movement == pytest.approx(1.0)


def test_step_wrap_355_to_5():
    azimuth, movement = _step_azimuth(355.0, 10.0)
    assert azimuth == pytest.approx(5.0)
    assert movement == pytest.approx(10.0)


def test_step_no_wrap_linear_movement():
    azimuth, movement = _step_azimuth(100.0, 10.0)
    assert azimuth == pytest.approx(110.0)
    assert movement == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# Streamlit inference uses the identical encoding + feature order
# ---------------------------------------------------------------------------


def test_streamlit_inference_matches_environment_encoding(monkeypatch):
    streamlit_dir = PROJECT_ROOT / "streamlit_app"
    if str(streamlit_dir) not in sys.path:
        sys.path.insert(0, str(streamlit_dir))

    try:
        import importlib

        models = importlib.import_module("utils.models")
    except Exception as exc:  # pragma: no cover - optional app deps
        pytest.skip(f"Streamlit inference module unavailable: {exc}")

    captured: dict[str, np.ndarray] = {}

    class _DummyModel:
        def predict(self, observation, deterministic=True):
            captured["obs"] = np.asarray(observation)
            return np.array([[1.0, 2.0]], dtype=np.float64), None

    class _DummyNormalizer:
        def transform(self, values):
            return np.zeros((values.shape[0], len(STATE_COLUMNS)), dtype=np.float32)

    monkeypatch.setattr(models, "load_sac_model", lambda: _DummyModel())
    monkeypatch.setattr(models, "load_sac_normalizer", lambda: _DummyNormalizer())

    config = _make_config()
    for azimuth, tilt in [(0.0, 45.0), (90.0, 45.0), (359.0, 30.0), (180.0, 60.0)]:
        raw = np.concatenate(
            [np.zeros(len(STATE_COLUMNS)), [azimuth, tilt]]
        ).astype(np.float64)
        models.predict_sac_action(raw)
        streamlit_panel = captured["obs"][0][len(STATE_COLUMNS):]
        env_panel = _normalized_panel_state(azimuth, tilt, config)
        assert np.allclose(streamlit_panel, env_panel, atol=1e-6)
        assert captured["obs"].shape[1] == len(STATE_COLUMNS) + len(
            PANEL_OBSERVATION_FEATURES
        )