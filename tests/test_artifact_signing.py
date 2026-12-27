"""Artifact signature tests."""

from __future__ import annotations

import joblib
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.core.exceptions import ModelCompatibilityError


@pytest.fixture
def aegis():
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    return AegisModel(LogisticRegression().fit(X, y)).fit(X)


def test_signed_artifact_roundtrip(aegis, tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_ARTIFACT_KEY", "key")
    path = tmp_path / "m.aegis"
    aegis.save(path)
    assert (tmp_path / "m.aegis.sig").exists()
    assert AegisModel.load(path).is_fitted
    with pytest.raises(ModelCompatibilityError, match="signature"):
        AegisModel.load(path, signing_key="other")


def test_altered_artifact_is_refused_before_unpickling(aegis, tmp_path):
    path, marker = tmp_path / "m.aegis", tmp_path / "executed"
    aegis.save(path, signing_key="key")

    class Payload:
        def __reduce__(self):
            return open, (str(marker), "w")

    joblib.dump(Payload(), path)
    with pytest.raises(ModelCompatibilityError, match="signature"):
        AegisModel.load(path, signing_key="key")
    assert not marker.exists()


def test_unsigned_artifact_is_refused_when_key_is_set(aegis, tmp_path):
    path = tmp_path / "m.aegis"
    aegis.save(path, signing_key="key")
    aegis.save(path)  # Replaces the signed version and drops its signature
    assert AegisModel.load(path).is_fitted
    with pytest.raises(ModelCompatibilityError, match="not signed"):
        AegisModel.load(path, signing_key="key")
