"""
Unit tests for the AegisAI FastAPI real-time REST API.
"""

from __future__ import annotations

import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from fastapi.testclient import TestClient

from aegis import AegisModel
from aegis.api.app import create_app


@pytest.fixture
def api_client():
    X, y = make_classification(n_samples=60, n_features=5, random_state=42)
    clf = LogisticRegression(random_state=42)
    clf.fit(X, y)
    aegis = AegisModel(clf)
    aegis.fit(X)

    app = create_app(model=aegis, window_size=50)
    client = TestClient(app)
    return client, X


def test_api_health_endpoint(api_client):
    client, _ = api_client
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["framework"] == "scikit-learn"
    assert data["is_fitted"] is True


def test_api_predict_single_sample(api_client):
    client, X = api_client
    payload = {
        "sample": list(X[0]),
        "event_id": "test_req_01",
    }
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["event_id"] == "test_req_01"
    assert "trust_score" in data
    assert "latency_ms" in data
    assert data["latency_ms"] > 0.0
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]


def test_api_predict_batch(api_client):
    client, X = api_client
    payload = {
        "samples": [list(x) for x in X[:3]],
    }
    response = client.post("/v1/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 3
    assert data[0]["event_id"] == "batch_1"


def test_api_metrics_endpoint(api_client):
    client, X = api_client
    # Send a sample first
    client.post("/v1/predict", json={"sample": list(X[0])})

    response = client.get("/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["total_events"] >= 1
    assert "rolling_trust_score" in data
    assert "avg_latency_ms" in data


def test_api_audit_endpoint(api_client):
    client, X = api_client
    payload = {
        "samples": [list(x) for x in X[:10]],
        "labels": [0, 1] * 5,
    }
    response = client.post("/v1/audit", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "metrics" in data
    assert "total_samples" in data["metrics"]


def test_api_uninitialized_model():
    app = create_app(model=None)
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "uninitialized"

    predict_resp = client.post("/v1/predict", json={"sample": [1.0, 2.0, 3.0]})
    assert predict_resp.status_code == 503


def test_api_auto_boot_from_env_var(tmp_path, monkeypatch):
    X, y = make_classification(n_samples=50, n_features=4, random_state=42)
    clf = LogisticRegression(random_state=42).fit(X, y)
    aegis = AegisModel(clf).fit(X)

    artifact_path = tmp_path / "boot_model.aegis"
    aegis.save(artifact_path)

    monkeypatch.setenv("AEGIS_MODEL_PATH", str(artifact_path))
    app = create_app(model=None)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["is_fitted"] is True
