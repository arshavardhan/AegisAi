import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis.calibration.calibrator import ProbabilityCalibrator
from aegis.core.exceptions import PredictionError
from aegis.wrappers.sklearn_wrapper import SklearnWrapper


def test_binary_calibration_sigmoid():
    probs = np.array([
        [0.85, 0.15],
        [0.70, 0.30],
        [0.35, 0.65],
        [0.10, 0.90],
    ])
    y = np.array([0, 0, 1, 1])

    calibrator = ProbabilityCalibrator(method="sigmoid").fit(probs, y)
    assert calibrator.is_fitted is True

    calibrated = calibrator.transform(probs)
    assert calibrated.shape == (4, 2)
    assert np.all(calibrated >= 0.0)
    assert np.all(calibrated <= 1.0)
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_binary_calibration_isotonic():
    probs = np.array([
        [0.9, 0.1],
        [0.6, 0.4],
        [0.4, 0.6],
        [0.1, 0.9],
    ])
    y = np.array([0, 0, 1, 1])

    calibrator = ProbabilityCalibrator(method="isotonic").fit(probs, y)
    assert calibrator.is_fitted is True

    calibrated = calibrator.transform(probs)
    assert calibrated.shape == (4, 2)
    assert np.all(calibrated >= 0.0)
    assert np.all(calibrated <= 1.0)
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_multiclass_calibration_sigmoid():
    probs = np.array([
        [0.70, 0.20, 0.10],
        [0.15, 0.75, 0.10],
        [0.10, 0.20, 0.70],
        [0.60, 0.30, 0.10],
    ])
    y = np.array([0, 1, 2, 0])

    calibrator = ProbabilityCalibrator(method="sigmoid").fit(probs, y)
    assert calibrator.is_fitted is True

    calibrated = calibrator.transform(probs)
    assert calibrated.shape == (4, 3)
    assert np.all(calibrated >= 0.0)
    assert np.all(calibrated <= 1.0)
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_multiclass_calibration_isotonic():
    probs = np.array([
        [0.80, 0.10, 0.10],
        [0.10, 0.80, 0.10],
        [0.10, 0.10, 0.80],
        [0.20, 0.70, 0.10],
    ])
    y = np.array([0, 1, 2, 1])

    calibrator = ProbabilityCalibrator(method="isotonic").fit(probs, y)
    calibrated = calibrator.transform(probs)
    assert calibrated.shape == (4, 3)
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_calibrator_rejects_unfitted_transform():
    calibrator = ProbabilityCalibrator()
    with pytest.raises(PredictionError, match="not fitted"):
        calibrator.transform(np.array([[0.5, 0.5]]))


def test_calibrator_rejects_invalid_method():
    with pytest.raises(ValueError, match="Unsupported calibration method"):
        ProbabilityCalibrator(method="unknown_method")  # type: ignore


def test_calibrator_rejects_single_class():
    probs = np.array([[0.5, 0.5], [0.6, 0.4]])
    y = np.array([0, 0])  # Only one distinct class
    with pytest.raises(PredictionError, match="at least 2 distinct classes"):
        ProbabilityCalibrator().fit(probs, y)


def test_wrapper_calibration_end_to_end():
    X, y = make_classification(n_samples=120, n_features=4, random_state=42)
    X_train, y_train = X[:80], y[:80]
    X_val, y_val = X[80:], y[80:]

    clf = LogisticRegression(random_state=42)
    clf.fit(X_train, y_train)

    wrapper = SklearnWrapper(clf)
    assert wrapper.is_calibrated is False

    wrapper.calibrate(X_val, y_val, method="sigmoid")
    assert wrapper.is_calibrated is True

    raw_probs = wrapper.raw_predict_proba(X_val[:5])
    cal_probs = wrapper.predict_proba(X_val[:5])

    assert raw_probs.shape == (5, 2)
    assert cal_probs.shape == (5, 2)
    assert np.allclose(cal_probs.sum(axis=1), 1.0)
