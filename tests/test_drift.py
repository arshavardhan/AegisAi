"""Drift detector and metric tests."""

from __future__ import annotations

import numpy as np
import pytest

from aegis.core.exceptions import ValidationError
from aegis.drift import ConceptDriftDetector, DataDriftDetector
from aegis.drift.metrics import drift_summary, jensen_shannon_divergence, psi


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("n_features", [1, 10])
def test_false_alarm_rate_matches_significance_level(rng, n_features):
    alarms = [
        DataDriftDetector(threshold=0.05)
        .fit(rng.normal(size=(200, n_features)))
        .detect(rng.normal(size=(200, n_features)))
        for _ in range(200)
    ]
    assert np.mean(alarms) < 0.10


def test_real_drift_is_detected_and_located(rng):
    detector = DataDriftDetector().fit(rng.normal(size=(300, 3)))
    current = rng.normal(size=(300, 3))
    current[:, 1] += 1.0
    summary = detector.summary(current)
    assert summary["drift_detected"] is True
    scores = summary["feature_scores"]
    assert max(scores, key=scores.get) == 1


def test_output_drift(rng):
    detector = ConceptDriftDetector().fit(rng.beta(2, 5, 300))
    assert detector.summary(rng.beta(5, 2, 300))["drift_detected"] is True
    same = [detector.detect(rng.beta(2, 5, 300)) for _ in range(50)]
    assert np.mean(same) < 0.3


def test_invalid_drift_input(rng):
    detector = DataDriftDetector()
    with pytest.raises(ValidationError):
        detector.score([[1.0]])
    detector.fit(rng.normal(size=(20, 3)))
    with pytest.raises(ValidationError, match="Feature count"):
        detector.score(rng.normal(size=(20, 2)))
    with pytest.raises(ValidationError):
        DataDriftDetector(threshold=1.5)


def test_psi_works_on_any_scale(rng):
    reference = rng.normal(100, 10, 2000)
    assert psi(reference, rng.normal(100, 10, 2000)) < 0.1
    assert psi(reference, rng.normal(130, 10, 2000)) > 0.25
    assert psi(np.ones(100), np.full(100, 2.0)) > 0.25


def test_drift_summary_accepts_different_sample_sizes(rng):
    summary = drift_summary(rng.normal(size=100), rng.normal(size=80))
    assert all(np.isfinite(value) for value in summary.values())


def test_js_divergence_is_bounded_by_one():
    assert jensen_shannon_divergence([1, 0], [0, 1]) == pytest.approx(1.0, abs=1e-6)
