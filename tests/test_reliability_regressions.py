"""Regression tests for wrong results found in the 0.2.0 review."""

from __future__ import annotations

import subprocess
import sys
import threading
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aegis import AegisModel, ProbabilityCalibrator, RealtimeMonitor
from aegis.core.enums import Recommendation
from aegis.core.exceptions import (
    ModelCompatibilityError,
    PredictionError,
    ValidationError,
)
from aegis.ood.zscore import ZScoreOODDetector
from aegis.scoring.aggregator import ScoreAggregator, ScoreInputs
from aegis.scoring.trust import TrustScorer
from aegis.scoring.weighting import ScoreWeights


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --- Calibration -----------------------------------------------------------


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_follows_column_order_not_sorted_labels(rng, method):
    p = rng.uniform(size=1000)  # probability of "cat", which is column 1
    y = np.where(rng.uniform(size=1000) < p, "cat", "dog")
    calibrator = ProbabilityCalibrator(method).fit(
        np.column_stack([1 - p, p]), y, classes=["dog", "cat"]
    )
    assert calibrator.transform([[0.1, 0.9]])[0, 1] > 0.75


def test_calibration_requires_every_class(rng):
    probs = rng.dirichlet(np.ones(3), size=20)
    for y in ([0, 2] * 10, [0, 1, 2, 9] * 5):
        with pytest.raises(PredictionError):
            ProbabilityCalibrator().fit(probs, y, classes=[0, 1, 2])


def test_multiclass_row_without_mass_is_still_a_distribution():
    probs = np.eye(3)[[0, 1, 2] * 10]
    calibrator = ProbabilityCalibrator("isotonic").fit(probs, [0, 1, 2] * 10)
    row = calibrator.transform([[0.0, 0.0, 0.0]])
    assert row.sum() == pytest.approx(1.0)


def test_sigmoid_calibration_repairs_overconfidence(rng):
    true_p = rng.uniform(0.02, 0.98, size=6000)
    y = (rng.uniform(size=6000) < true_p).astype(int)
    logit = np.log(true_p / (1 - true_p))
    overconfident = 1 / (1 + np.exp(-3 * logit))
    calibrator = ProbabilityCalibrator().fit(
        np.column_stack([1 - overconfident, overconfident]), y
    )
    fixed = calibrator.transform(
        np.column_stack([1 - overconfident, overconfident])
    )[:, 1]
    assert np.abs(fixed - true_p).mean() < 0.03


def test_confidence_belongs_to_the_predicted_class(rng):
    X = rng.normal(size=(2000, 3))
    y = (X[:, 0] + rng.normal(size=2000) > 0).astype(int)
    model = LogisticRegression(class_weight={0: 1, 1: 12}).fit(X, y)
    aegis = AegisModel(model).fit(X).calibrate(X, y)

    reports = aegis.predict_batch(X)
    probs = aegis.wrapper.predict_proba(X)
    predictions = np.array([r.prediction for r in reports])
    confidence = np.array([r.confidence for r in reports])

    flipped = probs.argmax(axis=1) != predictions
    assert flipped.sum() > 100  # The scenario really occurs
    np.testing.assert_allclose(
        confidence, probs[np.arange(len(X)), predictions]
    )
    accuracy = (predictions == y)[flipped].mean()
    assert confidence[flipped].mean() == pytest.approx(accuracy, abs=0.08)


# --- Trust policy ----------------------------------------------------------


def test_ood_input_is_never_auto_approved():
    scorer = TrustScorer(ScoreAggregator(ScoreWeights(0.6, 0.3, 0.1, 0.0)))
    result = scorer.compute(
        confidence=1.0, entropy=0.0, ood_score=1.0, is_ood=True
    )
    assert result.recommendation == Recommendation.HUMAN_REVIEW


def test_unmeasured_drift_does_not_raise_trust():
    weights = {"confidence": 0.4, "uncertainty": 0.2, "ood": 0.2}
    signals = {"confidence": 0.5, "uncertainty": 0.5, "ood_risk": 0.5}
    without = ScoreAggregator(ScoreWeights(**weights, drift=0.0))
    with_drift = ScoreAggregator(ScoreWeights(**weights, drift=0.2))
    unmeasured = with_drift.aggregate(ScoreInputs(**signals))
    assert unmeasured == pytest.approx(without.aggregate(ScoreInputs(**signals)))
    assert with_drift.aggregate(ScoreInputs(**signals, drift=1.0)) < unmeasured


# --- OOD -------------------------------------------------------------------


def test_constant_feature_ignores_rounding_error(rng):
    X = np.column_stack([rng.normal(size=1003), np.full(1003, 0.1)])
    assert ZScoreOODDetector().fit(X).score([[0.0, 0.1 + 1e-9]])[0] < 1.0


def test_reference_flag_rate_controls_false_alarms(rng):
    reference, fresh = rng.normal(size=(2, 4000, 100))
    assert ZScoreOODDetector().fit(reference).predict(fresh).mean() > 0.15
    detector = ZScoreOODDetector(reference_flag_rate=0.01).fit(reference)
    assert detector.predict(fresh).mean() < 0.03
    assert detector.predict(fresh[:1] + 20.0)[0]


# --- Inputs ----------------------------------------------------------------


def named_pipeline(X, y):
    return Pipeline(
        [
            ("scale", ColumnTransformer([("n", StandardScaler(), ["a", "b"])])),
            ("clf", LogisticRegression()),
        ]
    ).fit(X, y)


def test_column_order_does_not_change_results(rng):
    X = pd.DataFrame(rng.normal(size=(200, 2)) * [1, 50], columns=["a", "b"])
    y = (X["a"] > 0).astype(int)
    for model in (named_pipeline(X, y), LogisticRegression().fit(X.to_numpy(), y)):
        aegis = AegisModel(model).fit(X)
        assert aegis.predict_batch(X[:9]) == aegis.predict_batch(X[["b", "a"]][:9])
        with pytest.raises(PredictionError, match="missing features"):
            aegis.predict(X[["a"]])


def test_preprocessing_failure_is_reported(rng):
    X = pd.DataFrame(rng.normal(size=(50, 2)), columns=["a", "b"])
    aegis = AegisModel(named_pipeline(X, X["a"] > 0)).fit(X)
    with pytest.raises(PredictionError):
        aegis.wrapper.transform_features(X[["a"]])


def test_audit_rejects_wrong_number_of_labels(rng):
    X = rng.normal(size=(30, 2))
    aegis = AegisModel(LogisticRegression().fit(X, X[:, 0] > 0)).fit(X)
    with pytest.raises(ValidationError):
        aegis.audit(X, y=[True])


# --- Frameworks ------------------------------------------------------------


def test_regressors_are_rejected(rng):
    X = rng.normal(size=(40, 2))
    for module, name in (("xgboost", "XGBRegressor"), ("lightgbm", "LGBMRegressor")):
        regressor = getattr(pytest.importorskip(module), name)(n_estimators=2)
        with pytest.raises(ModelCompatibilityError):
            AegisModel(regressor.fit(X, X[:, 0]))


@pytest.mark.parametrize(
    ("module", "name", "options"),
    [
        ("xgboost", "XGBClassifier", {"n_estimators": 5}),
        ("lightgbm", "LGBMClassifier", {"n_estimators": 5, "verbose": -1}),
        (
            "catboost",
            "CatBoostClassifier",
            {"iterations": 5, "verbose": 0, "allow_writing_files": False},
        ),
    ],
)
def test_real_boosting_models_end_to_end(module, name, options, tmp_path):
    classifier = getattr(pytest.importorskip(module), name)(**options)
    X, y = make_classification(300, 6, n_informative=4, n_classes=3, random_state=0)
    aegis = AegisModel(classifier.fit(X, y)).fit(X).calibrate(X, y)
    assert aegis.wrapper.framework == module

    reports = aegis.predict_batch(X[:20])
    assert {r.prediction for r in reports} <= {0, 1, 2}
    aegis.save(tmp_path / "m.aegis")
    assert AegisModel.load(tmp_path / "m.aegis").predict_batch(X[:20]) == reports


def test_tensorflow_single_sigmoid_predicts_both_classes():
    from aegis.wrappers.tensorflow_wrapper import TensorFlowWrapper

    class Model:
        def predict(self, x, verbose=0):
            return np.asarray(x)[:, :1]

    class FakeTensorFlow:
        class keras:
            pass

    FakeTensorFlow.keras.Model = Model
    with patch("aegis.wrappers.tensorflow_wrapper.tf", FakeTensorFlow):
        wrapper = TensorFlowWrapper(Model(), classes=["no", "yes"])
        assert wrapper.predict([[0.9], [0.2]]).tolist() == ["yes", "no"]


def test_torch_models_defined_by_the_user():
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module):
        def __init__(self, outputs):
            super().__init__()
            self.layer = torch.nn.Linear(3, outputs)

        def forward(self, x):
            return self.layer(x)

    X = np.random.default_rng(0).normal(size=(50, 3))
    for outputs, n_classes in ((1, 2), (4, 4)):
        aegis = AegisModel(Net(outputs)).fit(X)
        assert aegis.wrapper.framework == "pytorch"
        assert aegis.wrapper.predict_proba(X).shape == (50, n_classes)
        assert len(aegis.predict_batch(X)) == 50


def test_import_does_not_load_ml_frameworks():
    code = (
        "import sys, aegis; "
        "print([m for m in ('torch','tensorflow','xgboost','lightgbm',"
        "'catboost','transformers','fastapi') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


# --- Monitor ---------------------------------------------------------------


def test_monitor_is_thread_safe(rng):
    X = rng.normal(size=(100, 2))
    aegis = AegisModel(LogisticRegression().fit(X, X[:, 0] > 0)).fit(X)
    monitor = RealtimeMonitor(aegis, window_size=20)
    errors = []

    def work():
        try:
            for _ in range(20):
                monitor.process_batch(X[:10])
                monitor.get_metrics()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert monitor.total_events == 1600


def test_monitor_logs_failing_callbacks(rng, caplog):
    X = rng.normal(size=(50, 2))
    aegis = AegisModel(LogisticRegression().fit(X, X[:, 0] > 0)).fit(X)

    def broken(event):
        raise RuntimeError("pager is down")

    monitor = RealtimeMonitor(aegis, on_event=broken)
    monitor.process_sample(X[0])
    assert "pager is down" in caplog.text
