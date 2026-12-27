"""
PyTorch model wrapper.

This wrapper adapts PyTorch models to the AegisAI
BaseModelWrapper interface.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.core.types import ModelInput, ProbabilityVector
from aegis.wrappers.base import BaseModelWrapper


class PyTorchWrapper(BaseModelWrapper):
    """
    Wrapper for PyTorch models.
    """

    @property
    def framework(self) -> str:
        return "pytorch"

    def __init__(
        self,
        model: Any,
        classes: Any | None = None,
    ) -> None:
        if torch is None:
            raise ImportError(
                "PyTorch is not installed. "
                "Install it with: pip install torch"
            )

        super().__init__(model)
        self.validate()
        self._classes = classes
        self._n_classes = 2

        if hasattr(self.model, "eval") and callable(self.model.eval):
            self.model.eval()

    def validate(self) -> None:
        """
        Validate the wrapped model.
        """
        if torch is not None and not isinstance(self.model, getattr(torch.nn, "Module", ())):
            raise ModelCompatibilityError(
                "Expected a torch.nn.Module."
            )

    def _to_tensor(self, X: ModelInput) -> torch.Tensor:
        """
        Convert input into a float32 tensor.
        """
        tensor_cls = getattr(torch, "Tensor", ())
        if isinstance(tensor_cls, type) and isinstance(X, tensor_cls):
            tensor = X.float()
        else:
            tensor = torch.tensor(
                np.asarray(X),
                dtype=torch.float32,
            )

        # Run on whichever device holds the model.
        try:
            device = next(iter(self.model.parameters())).device
        except (AttributeError, StopIteration, TypeError):
            return tensor
        return tensor.to(device)

    def _raw_probabilities(self, X: ModelInput) -> np.ndarray:
        """Return uncalibrated probabilities, one column per class.

        The model must output logits: either one column per class, or a
        single logit per sample for binary classification.
        """
        x = self._to_tensor(X)

        with torch.no_grad():
            logits = self.model(x)

        if logits.ndim == 1 or logits.shape[1] == 1:
            p1 = (
                torch.sigmoid(logits.reshape(-1))
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            probs = np.column_stack((1.0 - p1, p1))
        else:
            probs = (
                torch.softmax(logits, dim=1)
                .cpu()
                .numpy()
                .astype(np.float64)
            )

        self._n_classes = probs.shape[1]
        return probs

    def predict(self, X: ModelInput) -> np.ndarray:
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
        Predict class probabilities from the model's logits.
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
            f"PyTorchWrapper("
            f"model={self.model.__class__.__name__})"
        )