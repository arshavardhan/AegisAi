"""
TensorFlow / Keras model wrapper.

This wrapper adapts TensorFlow Keras models to the AegisAI
BaseModelWrapper interface.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.core.types import ModelInput, ProbabilityVector
from aegis.wrappers.base import BaseModelWrapper


class TensorFlowWrapper(BaseModelWrapper):
    """
    Wrapper for TensorFlow / Keras models.
    """

    @property
    def framework(self) -> str:
        return "tensorflow"

    def __init__(
        self,
        model: Any,
        classes: Any | None = None,
    ) -> None:
        if tf is None:
            raise ImportError(
                "TensorFlow is not installed. "
                "Install it with: pip install tensorflow"
            )

        super().__init__(model)
        self.validate()
        self._classes = classes
        self._n_classes = 2

    def validate(self) -> None:
        """
        Validate that the wrapped object is a TensorFlow model.
        """
        if tf is not None and not isinstance(self.model, tf.keras.Model):
            raise ModelCompatibilityError(
                "Expected a tf.keras.Model."
            )

    def _to_numpy(self, X: ModelInput) -> np.ndarray:
        """
        Convert input to a NumPy array.
        """
        return np.asarray(X, dtype=np.float32)

    def _raw_probabilities(self, X: ModelInput) -> np.ndarray:
        """Return uncalibrated probabilities, one column per class."""
        outputs = np.asarray(
            self.model.predict(self._to_numpy(X), verbose=0),
            dtype=np.float64,
        )

        # Binary sigmoid output: shape (n,) or (n, 1)
        if outputs.ndim == 1 or (outputs.ndim == 2 and outputs.shape[1] == 1):
            p1 = outputs.reshape(-1)
            outputs = np.column_stack((1.0 - p1, p1))

        self._n_classes = outputs.shape[1]
        return outputs

    def predict(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Predict class labels.
        """
        try:
            probs = self._raw_probabilities(X)
            return self._labels_from_indices(
                np.argmax(probs, axis=1), probs.shape[1]
            )

        except Exception as exc:
            raise PredictionError(
                f"Prediction failed: {exc}"
            ) from exc

    def predict_proba(
        self,
        X: ModelInput,
    ) -> ProbabilityVector:
        """
        Predict class probabilities. The model must end in a softmax or
        sigmoid activation.
        """
        try:
            return self.apply_calibration(self._raw_probabilities(X))

        except Exception as exc:
            raise PredictionError(
                f"Probability prediction failed: {exc}"
            ) from exc

    def classes(self) -> np.ndarray:
        """Return the model's class labels."""
        if self._classes is not None:
            return np.asarray(self._classes)
        if hasattr(self.model, "classes_"):
            return np.asarray(self.model.classes_)
        return np.arange(self._n_classes)

    def __repr__(self) -> str:
        return (
            f"TensorFlowWrapper("
            f"model={self.model.__class__.__name__})"
        )