"""
Public model interface for AegisAI.

AegisModel is the primary user-facing API for applying AegisAI
reliability analysis to a supported classification model.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn

from aegis.core.artifact import read_artifact, write_artifact
from aegis.core.audit import AuditReport
from aegis.core.exceptions import ModelCompatibilityError
from aegis.core.pipeline import PredictionPipeline
from aegis.core.report import PredictionReport
from aegis.core.types import ModelInput
from aegis.ood.zscore import ZScoreOODDetector
from aegis.scoring.trust import TrustScorer
from aegis.wrappers.base import BaseModelWrapper
from aegis.version import __version__
from aegis.wrappers.sklearn_wrapper import SklearnWrapper

logger = logging.getLogger(__name__)


class AegisModel:
    """Unified reliability interface for supported ML classifiers.

    AegisModel wraps an already-trained classification estimator and
    adds reliability analysis around its predictions.

    Important:
        ``AegisModel.fit(X_train)`` does NOT train the underlying
        machine-learning estimator.

        The estimator must already be fitted.

        ``fit(X_train)`` trains AegisAI's reference-dependent
        reliability components, currently including OOD detection.
    """

    def __init__(
        self,
        model: Any,
        ood_detector: ZScoreOODDetector | None = None,
        trust_scorer: TrustScorer | None = None,
    ) -> None:
        """Initialize AegisAI around a supported model.

        Args:
            model:
                Already-trained classification estimator.
            ood_detector:
                Optional custom OOD detector.
            trust_scorer:
                Optional custom trust scoring engine.

        Raises:
            ModelCompatibilityError:
                If the supplied model is missing, unsupported, or
                incompatible with the AegisAI classification API.
        """
        if model is None:
            raise ModelCompatibilityError(
                "Model instance cannot be None."
            )

        if isinstance(model, BaseModelWrapper):
            self._model = model.model
            self._wrapper = model
        else:
            self._model = model
            self._wrapper = self._select_wrapper(model)

        if not self._wrapper.supports_reliability_pipeline:
            raise ModelCompatibilityError(
                f"{type(self._wrapper).__name__} generates text and has no "
                "class probabilities, so AegisModel cannot score it. "
                "Use the wrapper directly."
            )

        self._pipeline = PredictionPipeline(
            self._wrapper,
            ood_detector=ood_detector,
            trust_scorer=trust_scorer,
        )

    @property
    def model(self) -> Any:
        """Return the underlying machine-learning model."""
        return self._model

    @property
    def wrapper(self) -> BaseModelWrapper:
        """Return the model wrapper used by AegisAI."""
        return self._wrapper

    @property
    def pipeline(self) -> PredictionPipeline:
        """Return the underlying reliability pipeline."""
        return self._pipeline

    @property
    def feature_names(self) -> list[Any] | None:
        """Return the expected feature names in order, or None if unknown."""
        return self._pipeline.feature_names

    @property
    def is_fitted(self) -> bool:
        """Return whether AegisAI's reference components are fitted."""
        return self._pipeline.is_fitted

    def fit(
        self,
        X_train: ModelInput,
    ) -> "AegisModel":
        """Fit AegisAI's reference-dependent components.

        This method does not train the underlying estimator.

        Args:
            X_train:
                Training/reference features used by reliability
                components such as OOD detection.

        Returns:
            The current AegisModel instance.

        Example:
            >>> classifier.fit(X_train, y_train)
            >>> aegis = AegisModel(classifier)
            >>> aegis.fit(X_train)
        """
        self._pipeline.fit(X_train)
        return self

    def predict(
        self,
        X: ModelInput,
    ) -> PredictionReport:
        """Analyze the first input sample.

        Args:
            X:
                One or more input samples.

        Returns:
            Reliability report for the first sample.

        Raises:
            PredictionError:
                If AegisAI has not been fitted or prediction fails.
        """
        return self._pipeline.predict(X)

    def predict_batch(
        self,
        X: ModelInput,
    ) -> list[PredictionReport]:
        """Analyze every input sample.

        Args:
            X:
                Input samples.

        Returns:
            One reliability report per input sample.

        Raises:
            PredictionError:
                If AegisAI has not been fitted or prediction fails.
        """
        return self._pipeline.predict_batch(X)

    def calibrate(
        self,
        X_val: ModelInput,
        y_val: Any,
        method: str = "sigmoid",
    ) -> "AegisModel":
        """Calibrate model prediction probabilities using validation data.

        Args:
            X_val:
                Validation feature samples.
            y_val:
                True validation labels.
            method:
                Calibration algorithm: 'sigmoid' (Platt scaling) or 'isotonic'.

        Returns:
            The current AegisModel instance with calibration active.
        """
        self._wrapper.calibrate(X_val, y_val, method=method)
        return self

    @property
    def is_calibrated(self) -> bool:
        """Return whether probability calibration is active."""
        return self._wrapper.is_calibrated

    def predict_to_dataframe(
        self,
        X: ModelInput,
        include_input: bool = False,
    ) -> pd.DataFrame:
        """Analyze input samples and return results as a pandas DataFrame.

        Args:
            X:
                Input samples (DataFrame, NumPy array, or list).
            include_input:
                If True and X is a DataFrame, prepends the original input features.

        Returns:
            A pandas DataFrame containing predictions, trust scores, and risk levels.
        """
        reports = self.predict_batch(X)
        records = [
            {
                "prediction": r.prediction,
                "confidence": r.confidence,
                "uncertainty": r.uncertainty,
                "ood": r.ood,
                "ood_score": r.ood_score,
                "trust_score": r.trust_score,
                "risk_level": r.risk_level.value,
                "recommendation": r.recommendation.value,
            }
            for r in reports
        ]
        result_df = pd.DataFrame(records)

        if include_input and isinstance(X, pd.DataFrame):
            reset_X = X.reset_index(drop=True)
            return pd.concat([reset_X, result_df], axis=1)

        return result_df

    def audit(
        self,
        X: ModelInput,
        y: Any | None = None,
    ) -> AuditReport:
        """Perform a comprehensive dataset-level reliability audit.

        Args:
            X:
                Evaluation feature samples.
            y:
                Optional ground truth target labels. If provided, computes
                accuracy across trust tiers (selective accuracy audit).

        Returns:
            AuditReport containing aggregate reliability metrics, decision
            breakdowns, and error detection statistics.
        """
        reports = self.predict_batch(X)
        return AuditReport.from_reports(reports, y_true=y)

    def save(
        self,
        path: str | Path,
        compress: int = 3,
        metadata: dict[str, Any] | None = None,
        signing_key: str | bytes | None = None,
    ) -> str:
        """Save the fitted AegisModel and its complete reliability bundle to disk.

        Serializes the wrapped model, calibration parameters, OOD reference
        distributions, and trust scoring configurations into an immutable artifact.

        Args:
            path:
                Destination file path (e.g. 'model.aegis' or 'model.joblib').
            compress:
                Joblib compression level (0-9, default: 3).
            metadata:
                Optional custom metadata dictionary to embed in the artifact.
            signing_key:
                Secret used to write an HMAC-SHA256 signature next to the
                artifact (``<path>.sig``). Defaults to the
                AEGIS_ARTIFACT_KEY environment variable; unsigned if unset.

        Returns:
            Resolved absolute path to the saved artifact file.

        Raises:
            ModelCompatibilityError:
                If attempting to save an unfitted model.
        """
        if not self.is_fitted:
            raise ModelCompatibilityError(
                "Cannot save an unfitted AegisModel. Call fit(X_train) before saving."
            )

        resolved_path = Path(path).resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "format": "aegis_model_bundle",
            "aegis_version": __version__,
            "sklearn_version": sklearn.__version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "wrapper": self._wrapper,
            "pipeline": self._pipeline,
            "user_metadata": metadata or {},
        }

        write_artifact(
            bundle, resolved_path, compress=compress, key=signing_key
        )
        return str(resolved_path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        signing_key: str | bytes | None = None,
    ) -> "AegisModel":
        """Load a saved AegisModel artifact bundle from disk.

        Warning:
            Artifacts are Python pickles. Loading one can run arbitrary
            code, so only load files you trust. With a signing key, the
            signature is checked before anything is unpickled.

        Restores the full fitted prediction pipeline, including model wrapper,
        probability calibration, OOD reference baselines, and scoring weights.

        Args:
            path:
                Path to the saved artifact bundle.
            signing_key:
                Secret the artifact was signed with. Defaults to the
                AEGIS_ARTIFACT_KEY environment variable. When set, unsigned
                or altered artifacts are refused.

        Returns:
            Fully restored and fitted AegisModel ready for immediate inference.

        Raises:
            FileNotFoundError:
                If the artifact file does not exist.
            ModelCompatibilityError:
                If the artifact is invalid or corrupted.
        """
        resolved_path = Path(path).resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"AegisModel artifact not found at: {resolved_path}")

        try:
            bundle = read_artifact(resolved_path, key=signing_key)
        except ModelCompatibilityError:
            raise
        except Exception as exc:
            raise ModelCompatibilityError(
                f"Failed to load AegisModel artifact: {exc}. If the file is "
                "intact, it was probably saved with an incompatible "
                "scikit-learn version."
            ) from exc

        if not isinstance(bundle, dict) or bundle.get("format") != "aegis_model_bundle":
            raise ModelCompatibilityError(
                "Invalid AegisModel artifact: missing required bundle format header."
            )

        saved_sklearn = bundle.get("sklearn_version")
        if saved_sklearn is not None and saved_sklearn != sklearn.__version__:
            logger.warning(
                "Artifact was saved with scikit-learn %s but %s is installed. "
                "Predictions may differ; re-save the model to be safe.",
                saved_sklearn,
                sklearn.__version__,
            )

        wrapper = bundle["wrapper"]
        pipeline = bundle["pipeline"]

        # Restore instance bypassing __init__
        instance = cls.__new__(cls)
        instance._wrapper = wrapper
        instance._model = wrapper.model
        instance._pipeline = pipeline
        instance._metadata = bundle.get("user_metadata", {})
        instance._created_at = bundle.get("created_at")
        instance._saved_version = bundle.get("aegis_version")
        return instance

    @property
    def artifact_metadata(self) -> dict[str, Any]:
        """Return user metadata associated with the loaded model artifact."""
        return getattr(self, "_metadata", {})

    @staticmethod
    def _select_wrapper(
        model: Any,
    ) -> BaseModelWrapper:
        """Select the wrapper for a supported model.

        Supports scikit-learn, XGBoost, LightGBM, CatBoost, and any duck-typed
        classifier implementing predict() and predict_proba().

        Args:
            model:
                Model instance to wrap.

        Returns:
            Compatible model wrapper.

        Raises:
            ModelCompatibilityError:
                If the model belongs to an unsupported framework or lacks
                predict/predict_proba methods.
        """
        if isinstance(model, BaseModelWrapper):
            return model

        # Look at base classes too: a user's own torch.nn.Module or Keras
        # subclass is defined in the user's module, not in the framework's.
        roots = {
            base.__module__.split(".")[0].lower()
            for base in type(model).__mro__
        }

        # Framework checks come before scikit-learn because XGBoost and
        # LightGBM estimators also inherit from scikit-learn classes.
        if "xgboost" in roots:
            from aegis.wrappers.xgboost_wrapper import XGBoostWrapper
            return XGBoostWrapper(model)

        if "lightgbm" in roots:
            from aegis.wrappers.lightgbm_wrapper import LightGBMWrapper
            return LightGBMWrapper(model)

        if "catboost" in roots:
            from aegis.wrappers.catboost_wrapper import CatBoostWrapper
            return CatBoostWrapper(model)

        if "torch" in roots:
            from aegis.wrappers.pytorch_wrapper import PyTorchWrapper
            return PyTorchWrapper(model)

        if roots & {"tensorflow", "keras", "tf_keras"}:
            from aegis.wrappers.tensorflow_wrapper import TensorFlowWrapper
            return TensorFlowWrapper(model)

        if "transformers" in roots:
            from aegis.wrappers.huggingface_wrapper import HuggingFaceWrapper
            return HuggingFaceWrapper(model)

        if "sklearn" in roots:
            return SklearnWrapper(model)

        # Universal duck-typing fallback: any estimator with predict and predict_proba
        if callable(getattr(model, "predict", None)) and callable(
            getattr(model, "predict_proba", None)
        ):
            return SklearnWrapper(model)

        raise ModelCompatibilityError(
            "Unsupported model type: "
            f"{model.__class__.__module__}."
            f"{model.__class__.__name__}. "
            "Supported frameworks include scikit-learn, XGBoost, LightGBM, "
            "CatBoost, PyTorch, TensorFlow, HuggingFace, or any classifier "
            "implementing predict() and predict_proba()."
        )

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        return (
            f"{self.__class__.__name__}("
            f"model={self.model.__class__.__name__}, "
            f"wrapper={self.wrapper.framework}, "
            f"fitted={self.is_fitted})"
        )