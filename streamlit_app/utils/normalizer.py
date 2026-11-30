"""Observation normalizer for SAC inference.

Loads median / mean / standard-deviation statistics from the training
metadata produced by model_training/sac_tracker/train.py and applies the
exact z-score normalization used during SAC training (median imputation
for missing values).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import SAC_METADATA_PATH, SAC_OBSERVATION_ORDER


class ObservationNormalizer:
    """Median imputation + z-score normalization mirroring sac_tracker.config."""

    def __init__(self, medians: np.ndarray, means: np.ndarray, stds: np.ndarray) -> None:
        self.medians = np.asarray(medians, dtype=np.float64)
        self.means = np.asarray(means, dtype=np.float64)
        self.stds = np.asarray(stds, dtype=np.float64)

    @classmethod
    def from_metadata(cls, path: Path = SAC_METADATA_PATH) -> "ObservationNormalizer":
        metadata = json.loads(Path(path).read_text(encoding="utf-8"))
        normalizer = metadata["normalizer"]
        return cls(
            medians=np.array(normalizer["medians"], dtype=np.float64),
            means=np.array(normalizer["means"], dtype=np.float64),
            stds=np.array(normalizer["standard_deviations"], dtype=np.float64),
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        filled = np.where(np.isnan(values), self.medians, values)
        stds = np.where(self.stds < 1e-8, 1.0, self.stds)
        return ((filled - self.means) / stds).astype(np.float32)
