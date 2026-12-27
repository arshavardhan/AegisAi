"""
Probability calibration engine for AegisAI.

Calibrates raw model probability outputs to reflect empirical frequencies
using Platt scaling (sigmoid) or non-parametric isotonic regression.
"""

from __future__ import annotations

from typing import Any, Literal
import numpy as np
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize
from scipy.special import expit

from aegis.core.exceptions import PredictionError


CalibrationMethod = Literal["sigmoid", "isotonic"]


class _PlattScaler:
    """Platt scaling fitted on the log-odds of the model's probability.

    Uses Platt's smoothed targets, so small or perfectly separable
    validation sets cannot push probabilities to exactly 0 or 1.
    """

    _EPS = 1e-6

    def __init__(self) -> None:
        self.slope = 1.0
        self.intercept = 0.0

    def _logit(self, p: np.ndarray) -> np.ndarray:
        clipped = np.clip(p, self._EPS, 1.0 - self._EPS)
        return np.log(clipped) - np.log1p(-clipped)

    def fit(self, p: np.ndarray, y: np.ndarray) -> "_PlattScaler":
        z = self._logit(p)
        n_pos = float(y.sum())
        n_neg = float(len(y) - n_pos)
        target = np.where(
            y > 0.5,
            (n_pos + 1.0) / (n_pos + 2.0),
            1.0 / (n_neg + 2.0),
        )

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            score = params[0] * z + params[1]
            loss = np.mean(np.logaddexp(0.0, score) - target * score)
            residual = expit(score) - target
            return float(loss), np.array(
                [np.mean(residual * z), np.mean(residual)]
            )

        result = minimize(
            objective, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B"
        )
        if not np.all(np.isfinite(result.x)):
            raise PredictionError("Sigmoid calibration did not converge.")
        self.slope, self.intercept = map(float, result.x)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return expit(self.slope * self._logit(p) + self.intercept)


class ProbabilityCalibrator:
    """Model-agnostic probability calibrator.

    Transforms uncalibrated classification probabilities into well-calibrated
    probabilities using either Platt scaling (logistic regression) or
    isotonic regression.
    """

    def __init__(self, method: CalibrationMethod = "sigmoid") -> None:
        if method not in ("sigmoid", "isotonic"):
            raise ValueError(
                f"Unsupported calibration method '{method}'. "
                "Expected 'sigmoid' or 'isotonic'."
            )
        self.method: CalibrationMethod = method
        self.calibrators: list[Any] = []
        self.classes_: np.ndarray | None = None
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return whether the calibrator has been fitted."""
        return self._fitted

    def fit(
        self,
        probabilities: Any,
        y: Any,
        classes: Any | None = None,
    ) -> "ProbabilityCalibrator":
        """Fit the calibrator on validation probabilities and true targets.

        Args:
            probabilities:
                Uncalibrated probability matrix of shape (n_samples, n_classes).
            y:
                True class labels.
            classes:
                Class label of each probability column, in column order.
                If omitted, columns are assumed to follow the sorted unique
                labels in ``y``, which must then cover every column.

        Returns:
            Fitted ProbabilityCalibrator instance.
        """
        probs = np.asarray(probabilities, dtype=np.float64)
        targets = np.asarray(y)

        if probs.ndim != 2:
            raise PredictionError(
                "Probabilities must be a 2D array of shape (n_samples, n_classes)."
            )

        n_samples, n_classes = probs.shape
        if n_samples != len(targets):
            raise PredictionError(
                f"Sample count mismatch: got {n_samples} probability rows "
                f"and {len(targets)} target labels."
            )

        if n_classes < 2:
            raise PredictionError(
                "Classification requires at least 2 classes for calibration."
            )

        unique_targets = np.unique(targets)
        if len(unique_targets) < 2:
            raise PredictionError(
                "Validation targets must contain at least 2 distinct classes."
            )

        column_labels = (
            unique_targets if classes is None else np.asarray(classes)
        )
        if column_labels.ndim != 1 or len(column_labels) != n_classes:
            raise PredictionError(
                f"Got {n_classes} probability columns but "
                f"{len(column_labels)} class labels. Validation data must "
                "contain every class, or pass classes= explicitly."
            )
        unknown = set(unique_targets.tolist()) - set(column_labels.tolist())
        if unknown:
            raise PredictionError(
                "Validation targets contain labels the model does not "
                f"know: {sorted(map(str, unknown))}."
            )
        missing = set(column_labels.tolist()) - set(unique_targets.tolist())
        if missing:
            raise PredictionError(
                "Validation targets must contain every class. Missing: "
                f"{sorted(map(str, missing))}."
            )

        self.classes_ = column_labels
        # Binary: calibrate the second column. Multi-class: one-vs-rest.
        columns = [1] if n_classes == 2 else list(range(n_classes))
        self.calibrators = [
            self._fit_column(
                probs[:, idx],
                (targets == column_labels[idx]).astype(np.float64),
            )
            for idx in columns
        ]

        self._fitted = True
        return self

    def transform(self, probabilities: Any) -> np.ndarray:
        """Apply calibration to probability matrix.

        Args:
            probabilities:
                Uncalibrated probability matrix of shape (n_samples, n_classes).

        Returns:
            Calibrated probability matrix where each row sums to 1.0.
        """
        if not self._fitted:
            raise PredictionError(
                "ProbabilityCalibrator is not fitted. Call fit() before transform()."
            )

        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.ndim != 2:
            raise PredictionError("Input probabilities must be a 2D array.")

        n_samples, n_classes = probs.shape

        expected = 2 if len(self.calibrators) == 1 else len(self.calibrators)
        if n_classes != expected:
            raise PredictionError(
                f"Calibrator was fitted for {expected} classes, "
                f"got {n_classes} probability columns."
            )

        if n_classes == 2:
            p1 = self._apply_column(self.calibrators[0], probs[:, 1])
            return np.column_stack([1.0 - p1, p1])

        result = np.column_stack(
            [
                self._apply_column(cal, probs[:, idx])
                for idx, cal in enumerate(self.calibrators)
            ]
        )
        row_sums = result.sum(axis=1, keepdims=True)
        # One-vs-rest calibrators can all return 0 for a row; that carries
        # no information about the class, so fall back to uniform.
        empty = row_sums[:, 0] <= 0.0
        result[empty] = 1.0
        row_sums[empty] = float(n_classes)
        return result / row_sums

    def _fit_column(self, p: np.ndarray, y_bin: np.ndarray) -> Any:
        """Fit one binary calibrator."""
        if self.method == "isotonic":
            return IsotonicRegression(
                out_of_bounds="clip", y_min=0.0, y_max=1.0
            ).fit(p, y_bin)
        return _PlattScaler().fit(p, y_bin)

    @staticmethod
    def _apply_column(cal: Any, p: np.ndarray) -> np.ndarray:
        """Apply one binary calibrator."""
        if hasattr(cal, "predict_proba"):
            # Artifacts saved before 0.2.0 hold a LogisticRegression.
            values = cal.predict_proba(p.reshape(-1, 1))[:, 1]
        else:
            values = cal.predict(p)
        return np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"method='{self.method}', "
            f"fitted={self.is_fitted})"
        )
