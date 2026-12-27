"""
Unit tests for AegisModel artifact serialization (save & load).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.core.exceptions import ModelCompatibilityError


@pytest.fixture
def trained_classifier():
    X, y = make_classification(
        n_samples=150,
        n_features=5,
        n_informative=3,
        n_classes=2,
        random_state=42,
    )
    clf = LogisticRegression(random_state=42)
    clf.fit(X, y)
    return clf, X, y


def test_save_unfitted_model_raises_error(trained_classifier):
    clf, _, _ = trained_classifier
    aegis = AegisModel(clf)
    # Model is wrapped but aegis reference baseline has not been fitted
    with pytest.raises(ModelCompatibilityError, match="unfitted"):
        aegis.save("dummy_path.aegis")


def test_save_and_load_roundtrip_with_calibration(trained_classifier, tmp_path):
    clf, X, y = trained_classifier
    aegis = AegisModel(clf)
    aegis.fit(X)
    aegis.calibrate(X, y, method="sigmoid")

    # Evaluate baseline reports before saving
    test_samples = X[:10]
    orig_reports = aegis.predict_batch(test_samples)
    orig_trust = [r.trust_score for r in orig_reports]
    orig_conf = [r.confidence for r in orig_reports]
    orig_uncert = [r.uncertainty for r in orig_reports]
    orig_ood = [r.ood_score for r in orig_reports]

    # Save artifact
    artifact_path = tmp_path / "model_bundle.aegis"
    saved_path = aegis.save(
        artifact_path,
        compress=3,
        metadata={"model_name": "prod_clf", "version": "1.0.0"},
    )
    assert Path(saved_path).exists()

    # Load artifact
    restored = AegisModel.load(artifact_path)

    assert restored.is_fitted is True
    assert restored.is_calibrated is True
    assert restored.wrapper.framework == "scikit-learn"
    assert restored.artifact_metadata == {"model_name": "prod_clf", "version": "1.0.0"}

    # Evaluate restored model
    rest_reports = restored.predict_batch(test_samples)
    rest_trust = [r.trust_score for r in rest_reports]
    rest_conf = [r.confidence for r in rest_reports]
    rest_uncert = [r.uncertainty for r in rest_reports]
    rest_ood = [r.ood_score for r in rest_reports]

    # Numerical equivalence assertions
    np.testing.assert_allclose(rest_trust, orig_trust, atol=1e-7)
    np.testing.assert_allclose(rest_conf, orig_conf, atol=1e-7)
    np.testing.assert_allclose(rest_uncert, orig_uncert, atol=1e-7)
    np.testing.assert_allclose(rest_ood, orig_ood, atol=1e-7)


def test_save_and_load_isotonic_calibration(trained_classifier, tmp_path):
    clf, X, y = trained_classifier
    aegis = AegisModel(clf).fit(X).calibrate(X, y, method="isotonic")

    artifact_path = tmp_path / "isotonic_model.aegis"
    aegis.save(artifact_path)

    restored = AegisModel.load(artifact_path)
    assert restored.is_calibrated is True

    test_sample = X[:1]
    orig_p = aegis.predict(test_sample)
    rest_p = restored.predict(test_sample)

    assert orig_p.prediction == rest_p.prediction
    assert np.isclose(orig_p.trust_score, rest_p.trust_score, atol=1e-7)


def test_load_nonexistent_path_raises_not_found(tmp_path):
    fake_path = tmp_path / "does_not_exist.aegis"
    with pytest.raises(FileNotFoundError, match="not found"):
        AegisModel.load(fake_path)


def test_load_corrupted_artifact_raises_compatibility_error(tmp_path):
    corrupt_file = tmp_path / "corrupt.aegis"
    corrupt_file.write_text("not a valid joblib bundle", encoding="utf-8")

    with pytest.raises(ModelCompatibilityError):
        AegisModel.load(corrupt_file)
