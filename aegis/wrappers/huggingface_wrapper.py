"""
Hugging Face Transformers Pipeline wrapper.

Currently supported:
    - transformers.pipeline(task="text-classification")

Future versions will support:
    - AutoModelForSequenceClassification
    - SentenceTransformer
    - Token Classification
    - Zero-shot Classification
    - Question Answering
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

try:
    from transformers import Pipeline
except ImportError:
    Pipeline = None

from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.core.types import ModelInput, ProbabilityVector
from aegis.wrappers.base import BaseModelWrapper


class HuggingFaceWrapper(BaseModelWrapper):
    """
    Wrapper for Hugging Face text classification pipelines.
    """

    @property
    def framework(self) -> str:
        return "huggingface"

    def __init__(
        self,
        model: Any,
        classes: list[str] | None = None,
        feature_extractor: Callable[[Any], Any] | None = None,
    ) -> None:
        """Wrap a text-classification pipeline.

        Args:
            model: A ``transformers`` text-classification pipeline.
            classes: Class labels. Read from the model config if omitted.
            feature_extractor: Function turning a list of texts into a
                numeric matrix (for example sentence embeddings). Required
                by ``AegisModel``, whose OOD detector needs numbers.
        """
        if Pipeline is None:
            raise ImportError(
                "Transformers is not installed. "
                "Install it with: pip install transformers"
            )

        super().__init__(model)
        self.validate()
        self._classes = classes
        self._feature_extractor = feature_extractor

    def validate(self) -> None:
        """
        Validate the wrapped object.
        """
        if Pipeline is not None and not isinstance(self.model, Pipeline):
            raise ModelCompatibilityError(
                "Expected a transformers.Pipeline instance."
            )

        task = getattr(self.model, "task", None)
        if task is not None and task != "text-classification":
            raise ModelCompatibilityError(
                "Only text-classification pipelines are "
                "currently supported."
            )

    @staticmethod
    def _to_texts(X: ModelInput) -> list[str]:
        """Convert a string or a sequence of strings into a list."""
        if isinstance(X, str):
            return [X]
        return [str(text) for text in np.asarray(X, dtype=object).ravel()]

    def _run(self, X: ModelInput) -> list[list[dict[str, Any]]]:
        """Run the pipeline and return the scored labels of every sample."""
        outputs = self.model(self._to_texts(X), top_k=None)
        return [
            result if isinstance(result, list) else [result]
            for result in outputs
        ]

    def predict(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Predict labels for a string or a list of strings.
        """
        try:
            return np.asarray(
                [
                    max(result, key=lambda item: item["score"])["label"]
                    for result in self._run(X)
                ]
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
        Return class probabilities, with columns ordered as ``classes()``.
        """
        try:
            labels = self.classes().tolist()
            column = {label: idx for idx, label in enumerate(labels)}
            results = self._run(X)
            probs = np.zeros((len(results), len(labels)), dtype=np.float64)

            for row, result in enumerate(results):
                for item in result:
                    probs[row, column[item["label"]]] = float(item["score"])
                if len(result) == 1:
                    # Only the winning label was returned. The remainder is
                    # only attributable when there is one other class.
                    if len(labels) != 2:
                        raise PredictionError(
                            "Pipeline did not return a score for every class."
                        )
                    winner = column[result[0]["label"]]
                    probs[row, 1 - winner] = 1.0 - probs[row, winner]

            return self.apply_calibration(probs)

        except Exception as exc:
            raise PredictionError(
                f"Probability prediction failed: {exc}"
            ) from exc

    def transform_features(self, X: ModelInput) -> Any:
        """Convert texts into numeric features for OOD detection."""
        if self._feature_extractor is None:
            raise ModelCompatibilityError(
                "OOD detection needs numeric features. Pass "
                "feature_extractor= to HuggingFaceWrapper, for example a "
                "function returning sentence embeddings."
            )
        return self._feature_extractor(self._to_texts(X))

    def classes(self) -> np.ndarray:
        """Return the classifier's class labels."""
        if self._classes is not None:
            return np.asarray(self._classes)
        if (
            hasattr(self.model, "model")
            and hasattr(self.model.model, "config")
            and hasattr(self.model.model.config, "id2label")
        ):
            return np.asarray(list(self.model.model.config.id2label.values()))
        return np.array(["NEGATIVE", "POSITIVE"])

    def labels(
        self,
        X: ModelInput,
    ) -> list[str]:
        """
        Return predicted labels.
        """
        return self.predict(X).tolist()

    def scores(
        self,
        X: ModelInput,
    ) -> np.ndarray:
        """
        Return confidence scores only.
        """
        return np.max(self.predict_proba(X), axis=1)

    def __repr__(self) -> str:
        return (
            f"HuggingFaceWrapper("
            f"task={self.model.task})"
        )