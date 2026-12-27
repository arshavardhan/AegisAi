"""Security, input handling and operations tests for the REST API."""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.api.app import create_app
from aegis.api.settings import ApiSettings

ADMIN = {"X-Admin-Key": "admin"}


@pytest.fixture
def aegis():
    X, y = make_classification(n_samples=80, n_features=4, random_state=0)
    return AegisModel(LogisticRegression().fit(X, y)).fit(X)


def client_for(model, **settings):
    return TestClient(
        create_app(model, settings=ApiSettings(**settings)),
        raise_server_exceptions=False,
    )


SAMPLE = {"sample": [0.1, 0.2, 0.3, 0.4]}


def test_api_key_is_enforced(aegis):
    client = client_for(aegis, api_key="secret")
    assert client.post("/v1/predict", json=SAMPLE).status_code == 401
    for key, expected in (("wrong", 401), ("secret", 200)):
        response = client.post(
            "/v1/predict", json=SAMPLE, headers={"X-API-Key": key}
        )
        assert response.status_code == expected
    assert client.get("/v1/metrics").status_code == 401
    assert client.get("/health").status_code == 200


def test_secrets_are_not_in_settings_repr():
    assert "secret" not in repr(ApiSettings(api_key="secret", admin_key="secret"))


def test_reload_is_disabled_without_admin_key(aegis):
    response = client_for(aegis, api_key="k").post(
        "/v1/model/reload", headers={"X-API-Key": "k"}
    )
    assert response.status_code == 403


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return open, (self.marker, "w")


def test_reload_never_loads_outside_the_model_directory(aegis, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    marker = tmp_path / "executed"
    evil = tmp_path / "evil.aegis"
    joblib.dump(_Payload(str(marker)), evil)

    client = client_for(aegis, admin_key="admin", model_dir=models)
    names = [str(evil), "../evil.aegis", "..\\evil.aegis", "C:evil.aegis",
             "\\\\host\\share\\evil.aegis", "..", ""]
    for name in names:
        response = client.post(
            "/v1/model/reload", params={"artifact": name}, headers=ADMIN
        )
        assert response.status_code == 400, name
    assert not marker.exists()


def test_reload_by_name(aegis, tmp_path):
    aegis.save(tmp_path / "next.aegis")
    client = client_for(None, admin_key="admin", model_dir=tmp_path)
    assert client.get("/ready").status_code == 503

    url = "/v1/model/reload"
    params = {"artifact": "next.aegis"}
    assert client.post(url, params=params).status_code == 401
    assert client.post(url, params=params, headers=ADMIN).status_code == 200
    assert client.get("/ready").status_code == 200
    missing = client.post(url, params={"artifact": "no.aegis"}, headers=ADMIN)
    assert missing.status_code == 404


def test_failed_reload_keeps_the_active_model(aegis, tmp_path):
    (tmp_path / "bad.aegis").write_text("garbage")
    client = client_for(aegis, admin_key="admin", model_dir=tmp_path)
    response = client.post(
        "/v1/model/reload", params={"artifact": "bad.aegis"}, headers=ADMIN
    )
    assert response.status_code == 500
    assert str(tmp_path) not in response.text
    assert client.post("/v1/predict", json=SAMPLE).status_code == 200


def test_reload_is_refused_with_several_workers(aegis):
    client = client_for(aegis, admin_key="admin", workers=4)
    assert client.post("/v1/model/reload", headers=ADMIN).status_code == 409


def test_named_features_are_matched_by_name():
    X = pd.DataFrame(
        np.random.default_rng(0).normal(size=(300, 2)), columns=["a", "b"]
    )
    y = (X["a"] > 0).astype(int)
    model = AegisModel(LogisticRegression().fit(X, y)).fit(X)
    client = client_for(model)

    results = [
        client.post("/v1/predict", json={"sample": sample}).json()
        for sample in ({"a": 2.0, "b": -2.0}, {"b": -2.0, "a": 2.0}, [2.0, -2.0])
    ]
    assert [r["prediction"] for r in results] == [1, 1, 1]
    assert len({r["trust_score"] for r in results}) == 1

    missing = client.post("/v1/predict", json={"sample": {"a": 2.0}})
    assert missing.status_code == 400
    assert "b" in missing.json()["detail"]


def test_named_features_are_refused_when_names_are_unknown(aegis):
    response = client_for(aegis).post(
        "/v1/predict", json={"sample": {"a": 1, "b": 2, "c": 3, "d": 4}}
    )
    assert response.status_code == 400


def test_size_limits(aegis):
    client = client_for(aegis, max_batch_size=2, max_body_bytes=500)
    row = SAMPLE["sample"]
    batch = {"samples": [row] * 3}
    assert client.post("/v1/predict/batch", json=batch).status_code == 413
    assert client.post("/v1/audit", json=batch).status_code == 413
    too_big = {"samples": [row] * 100}
    assert client.post("/v1/predict/batch", json=too_big).status_code == 413

    def chunks():  # no Content-Length header
        for _ in range(20):
            yield b" " * 100

    assert client.post("/v1/predict", content=chunks()).status_code == 413


@pytest.mark.parametrize("url", ["/v1/audit", "/v1/predict/batch"])
def test_malformed_batches_are_client_errors(aegis, url):
    client = client_for(aegis)
    assert client.post(url, json={"samples": []}).status_code == 422
    ragged = {"samples": [[1, 2, 3, 4], [1, 2]]}
    assert client.post(url, json=ragged).status_code == 400
    text = {"samples": [["x", 2, 3, 4]]}
    assert client.post(url, json=text).status_code == 400


def test_audit_rejects_mismatched_labels(aegis):
    body = {"samples": [SAMPLE["sample"]] * 3, "labels": [1]}
    assert client_for(aegis).post("/v1/audit", json=body).status_code == 400


def test_internal_errors_are_logged_but_not_disclosed(aegis, monkeypatch, caplog):
    def explode(*args, **kwargs):
        raise RuntimeError("internal detail")

    client = client_for(aegis)
    monkeypatch.setattr(client.app.state.monitor, "process_batch", explode)
    with caplog.at_level(logging.INFO, logger="aegis.api"):
        response = client.post(
            "/v1/predict", json=SAMPLE, headers={"X-Request-ID": "req-1"}
        )
    assert response.status_code == 500
    assert "internal detail" not in response.text
    assert response.headers["x-request-id"] == "req-1"
    assert "internal detail" in caplog.text
    assert "status=500" in caplog.text


def test_batch_uses_one_model_call(aegis, monkeypatch):
    client = client_for(aegis)
    calls = []
    original = aegis.wrapper.predict
    monkeypatch.setattr(
        aegis.wrapper, "predict", lambda X: calls.append(1) or original(X)
    )
    response = client.post(
        "/v1/predict/batch", json={"samples": [SAMPLE["sample"]] * 50}
    )
    assert len(response.json()) == 50
    assert len(calls) == 1


def test_boolean_predictions_stay_boolean():
    X, y = make_classification(n_samples=80, n_features=4, random_state=0)
    y = y.astype(bool)
    model = AegisModel(LogisticRegression().fit(X, y)).fit(X)
    result = client_for(model).post("/v1/predict", json=SAMPLE).json()
    assert isinstance(result["prediction"], bool)
