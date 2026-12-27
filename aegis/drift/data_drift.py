"""
Statistical data drift detector.

Uses the Kolmogorov-Smirnov (KS) test to compare the
distribution of reference data against incoming data.

Reference:
    https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from aegis.core.exceptions import ValidationError
from aegis.drift.base import BaseDriftDetector


class DataDriftDetector(BaseDriftDetector):
    """
    Detect numerical data drift using the KS test.

    Each feature is tested independently. The dataset score is one minus
    the smallest p-value after a Bonferroni correction, so the false-alarm
    rate stays near ``threshold`` however many features are tested.
    """

    @staticmethod
    def _to_matrix(data: Any) -> np.ndarray:
        try:
            values = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "Drift data must be numeric."
            ) from exc
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValidationError(
                "Drift data must have shape (n_samples, n_features)."
            )
        if not np.all(np.isfinite(values)):
            raise ValidationError(
                "Drift data cannot contain NaN or infinite values."
            )
        return values

    def fit(self, reference_data: Any) -> "DataDriftDetector":
        """Store the reference dataset."""
        self.reference_data = self._to_matrix(reference_data)
        return self

    def _p_values(self, current_data: Any) -> np.ndarray:
        if self.reference_data is None:
            raise ValidationError("Detector must be fitted first.")
        current = self._to_matrix(current_data)
        n_features = self.reference_data.shape[1]
        if current.shape[1] != n_features:
            raise ValidationError(
                f"Feature count mismatch: expected {n_features}, "
                f"got {current.shape[1]}."
            )
        return np.array(
            [
                ks_2samp(self.reference_data[:, i], current[:, i]).pvalue
                for i in range(n_features)
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _score_from(p_values: np.ndarray) -> float:
        corrected = min(1.0, float(p_values.min()) * len(p_values))
        return float(np.clip(1.0 - corrected, 0.0, 1.0))

    def score(self, current_data: Any) -> float:
        """
        Compute the drift score.

        Returns:
            One minus the corrected p-value, in [0, 1].
            Higher means stronger evidence of drift.
        """
        return self._score_from(self._p_values(current_data))

    def feature_scores(self, current_data: Any) -> dict[int, float]:
        """Return the uncorrected score (1 - p) of every feature."""
        return self._feature_scores_from(self._p_values(current_data))

    @staticmethod
    def _feature_scores_from(p_values: np.ndarray) -> dict[int, float]:
        return {
            i: float(np.clip(1.0 - p, 0.0, 1.0))
            for i, p in enumerate(p_values)
        }

    def summary(self, current_data: Any) -> dict[str, Any]:
        """Return a drift summary."""
        p_values = self._p_values(current_data)
        score = self._score_from(p_values)
        return {
            "drift_score": score,
            "drift_detected": self.is_drift(score),
            "feature_scores": self._feature_scores_from(p_values),
        }
