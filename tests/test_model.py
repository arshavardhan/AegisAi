import numpy as np
import pytest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
)
from aegis.ood.zscore import ZScoreOODDetector
from aegis.scoring.trust import TrustScorer


def build_classifier():
    X, y = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )

    model = LogisticRegression(
        max_iter=500,
        random_state=42,
    )

    model.fit(X, y)

    return model, X


def test_aegis_model_wraps_sklearn_classifier():
    classifier, _ = build_classifier()

    model = AegisModel(classifier)

    assert model.model is classifier
    assert model.wrapper.framework == "scikit-learn"
    assert model.is_fitted is False


def test_aegis_fit_fits_reliability_components():
    classifier, X = build_classifier()

    model = AegisModel(classifier)

    result = model.fit(X)

    assert result is model
    assert model.is_fitted is True


def test_aegis_predict_requires_fit():
    classifier, X = build_classifier()

    model = AegisModel(classifier)

    with pytest.raises(
        PredictionError,
        match="not been fitted",
    ):
        model.predict(X[:1])


def test_aegis_predict_returns_report():
    classifier, X = build_classifier()

    model = AegisModel(classifier).fit(X)

    report = model.predict(X[:1])

    assert report.prediction in classifier.classes_
    assert 0.0 <= report.confidence <= 1.0
    assert 0.0 <= report.uncertainty <= 1.0
    assert 0.0 <= report.ood_score <= 1.0
    assert 0.0 <= report.trust_score <= 1.0


def test_aegis_predict_batch():
    classifier, X = build_classifier()

    model = AegisModel(classifier).fit(X)

    reports = model.predict_batch(X[:10])

    assert len(reports) == 10


def test_none_model_is_rejected():
    with pytest.raises(
        ModelCompatibilityError,
        match="cannot be None",
    ):
        AegisModel(None)


def test_unsupported_model_is_rejected():
    class FakeModel:
        pass

    with pytest.raises(
        ModelCompatibilityError,
        match="Unsupported model",
    ):
        AegisModel(FakeModel())


def test_pipeline_property_is_accessible():
    classifier, _ = build_classifier()

    model = AegisModel(classifier)

    assert model.pipeline is not None


def test_repr_contains_model_information():
    classifier, _ = build_classifier()

    model = AegisModel(classifier)

    representation = repr(model)

    assert "AegisModel" in representation
    assert "LogisticRegression" in representation
    assert "scikit-learn" in representation


def test_custom_ood_and_trust_scorer_passed_to_pipeline():
    classifier, _ = build_classifier()
    custom_ood = ZScoreOODDetector(threshold=4.5)
    custom_trust = TrustScorer()

    model = AegisModel(
        classifier,
        ood_detector=custom_ood,
        trust_scorer=custom_trust,
    )

    assert model.pipeline.ood is custom_ood
    assert model.pipeline.trust is custom_trust


def test_duck_typed_classifier_support():
    class CustomDuckTypedModel:
        def __init__(self):
            self.classes_ = np.array([0, 1])

        def fit(self, X, y=None):
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

        def predict_proba(self, X):
            n = len(X)
            probs = np.zeros((n, 2))
            probs[:, 0] = 0.8
            probs[:, 1] = 0.2
            return probs

    custom = CustomDuckTypedModel()
    aegis = AegisModel(custom)
    assert aegis.wrapper is not None
    X = np.random.randn(20, 3)
    aegis.fit(X)
    assert aegis.is_fitted is True

    report = aegis.predict(X[:1])
    assert report.prediction == 0
    assert np.isclose(report.confidence, 0.8)


def test_aegis_model_calibrate():
    classifier, X = build_classifier()
    X_train = X[:60]
    X_val = X[60:]
    y_val = classifier.predict(X_val)

    model = AegisModel(classifier).fit(X_train)
    assert model.is_calibrated is False

    result = model.calibrate(X_val, y_val, method="sigmoid")
    assert result is model
    assert model.is_calibrated is True

    report = model.predict(X_val[:1])
    assert 0.0 <= report.confidence <= 1.0
