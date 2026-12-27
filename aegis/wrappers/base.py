"""
Base wrapper interface for AegisAI model integrations.

AegisAI uses wrappers to provide a consistent interface between
different machine-learning frameworks and the reliability pipeline.

For the current classification pipeline, a supported wrapper must
provide:

    predict()
    predict_proba()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from aegis.core.exceptions import ModelCompatibilityError
from aegis.core.types import ModelInput, Prediction, ProbabilityVector


class BaseModelWrapper(ABC):
    """
    Abstract base class for AegisAI model wrappers.

    A wrapper adapts an underlying trained model to the interface
    required by the AegisAI reliability pipeline.

    Attributes:
        model:
            The underlying model instance.
    """

    #: False for wrappers whose model exposes no class probabilities and
    #: therefore cannot be scored by the classification pipeline.
    supports_reliability_pipeline: bool = True

    def __init__(self, model: Any) -> None:
        if model is None:
            raise ModelCompatibilityError(
                "Model instance cannot be None."
            )

        self._model = model
        self._calibrator: Any | None = None

    @property
    def model(self) -> Any:
        """Return the wrapped model instance."""
        return self._model

    @property
    def is_calibrated(self) -> bool:
        """Return whether probability calibration is active."""
        return self._calibrator is not None and getattr(self._calibrator, "is_fitted", False)

    def class_labels(self) -> np.ndarray | None:
        """Return the label of each probability column, or None if unknown."""
        classes = getattr(self, "classes", None)
        if not callable(classes):
            return None
        try:
            labels = np.asarray(classes())
        except ModelCompatibilityError:
            return None
        return labels if labels.ndim == 1 else None

    def _labels_from_indices(
        self,
        indices: np.ndarray,
        n_classes: int,
    ) -> np.ndarray:
        """Convert predicted column indices into class labels."""
        labels = self.class_labels()
        if labels is None:
            return indices
        if len(labels) != n_classes:
            raise ModelCompatibilityError(
                f"Model returned {n_classes} classes but "
                f"{len(labels)} class labels are configured."
            )
        return labels[indices]

    @property
    def calibrator(self) -> Any | None:
        """Return the active ProbabilityCalibrator instance."""
        return self._calibrator

    def calibrate(
        self,
        X_val: ModelInput,
        y_val: Any,
        method: str = "sigmoid",
    ) -> "BaseModelWrapper":
        """Calibrate model prediction probabilities using validation data.

        Args:
            X_val:
                Validation feature samples.
            y_val:
                True validation labels.
            method:
                Calibration algorithm: 'sigmoid' (Platt scaling) or 'isotonic'.

        Returns:
            The current wrapper instance with calibration active.
        """
        from aegis.calibration.calibrator import ProbabilityCalibrator

        raw_probs = self.raw_predict_proba(X_val)
        calibrator = ProbabilityCalibrator(method=method)  # type: ignore[arg-type]
        calibrator.fit(raw_probs, y_val, classes=self.class_labels())
        self._calibrator = calibrator
        return self

    def raw_predict_proba(self, X: ModelInput) -> np.ndarray:
        """Get uncalibrated raw model probabilities."""
        current_calibrator = self._calibrator
        try:
            self._calibrator = None
            return np.asarray(self.predict_proba(X), dtype=np.float64)
        finally:
            self._calibrator = current_calibrator

    def apply_calibration(
        self,
        probabilities: np.ndarray,
    ) -> np.ndarray:
        """Apply probability calibration if active, otherwise return probabilities unchanged."""
        if self._calibrator is not None and getattr(self._calibrator, "is_fitted", False):
            return self._calibrator.transform(probabilities)
        return probabilities

    @property
    @abstractmethod
    def framework(self) -> str:
        """
        Return the name of the underlying ML framework.

        Example:
            scikit-learn
        """

    @property
    def supports_predict(self) -> bool:
        """Return whether the model implements predict()."""
        return callable(
            getattr(
                self.model,
                "predict",
                None,
            )
        )

    @property
    def supports_predict_proba(self) -> bool:
        """Return whether the model implements predict_proba()."""
        return callable(
            getattr(
                self.model,
                "predict_proba",
                None,
            )
        )

    @property
    def supports_decision_function(self) -> bool:
        """Return whether the model implements decision_function()."""
        return callable(
            getattr(
                self.model,
                "decision_function",
                None,
            )
        )

    @abstractmethod
    def predict(
        self,
        X: ModelInput,
    ) -> Prediction | np.ndarray:
        """
        Generate model predictions.

        Args:
            X:
                Input samples.

        Returns:
            One prediction per input sample.
        """

    @abstractmethod
    def predict_proba(
        self,
        X: ModelInput,
    ) -> ProbabilityVector:
        """
        Generate class probabilities.

        Args:
            X:
                Input samples.

        Returns:
            Probability matrix with shape:

                (n_samples, n_classes)

        Raises:
            ModelCompatibilityError:
                If probability prediction is unavailable.
        """

    def decision_function(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Generate decision scores when supported.

        Args:
            X:
                Input samples.

        Returns:
            Decision scores.

        Raises:
            ModelCompatibilityError:
                If decision_function() is unavailable.
        """
        if not self.supports_decision_function:
            raise ModelCompatibilityError(
                f"{self.framework} model does not support "
                "decision_function()."
            )

        try:
            return np.asarray(
                self.model.decision_function(X)
            )
        except Exception as exc:
            raise ModelCompatibilityError(
                f"{self.framework} decision_function() failed: "
                f"{exc}"
            ) from exc

    def validate(self) -> None:
        """
        Validate the minimum model API required by AegisAI.

        For the current classification reliability pipeline,
        both predict() and predict_proba() are required.

        Raises:
            ModelCompatibilityError:
                If the model does not satisfy the required API.
        """
        if not self.supports_predict:
            raise ModelCompatibilityError(
                f"{self.framework} model must implement predict()."
            )

        if not self.supports_predict_proba:
            raise ModelCompatibilityError(
                f"{self.framework} model must implement "
                "predict_proba() for the current "
                "classification reliability pipeline."
            )

    def transform_features(
        self,
        X: ModelInput,
    ) -> Any:
        """Extract or transform features for reliability components.

        By default, returns the input features unchanged. Subclasses
        can override this if the model includes internal preprocessing
        (such as a scikit-learn Pipeline).

        Args:
            X:
                Input samples.

        Returns:
            Features transformed for downstream components such as OOD.
        """
        return X

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        return (
            f"{self.__class__.__name__}("
            f"framework='{self.framework}', "
            f"model={self.model.__class__.__name__})"
        )