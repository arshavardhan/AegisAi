"""
Tests of AegisAI Cloud against a real Postgres.

Set AEGIS_TEST_DATABASE_URL to an empty database that may be overwritten.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import os
import time
import uuid
from pathlib import Path

import pytest

asyncpg = pytest.importorskip("asyncpg")
jwt = pytest.importorskip("jwt")

import httpx  # noqa: E402
import joblib  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from aegis.cloud import alerts  # noqa: E402
from aegis.cloud.app import create_app  # noqa: E402
from aegis.cloud.db import create_pool  # noqa: E402
from aegis.cloud.samples import sample  # noqa: E402
from aegis.cloud.settings import CloudSettings  # noqa: E402
from aegis.cloud.worker import Worker  # noqa: E402

DATABASE_URL = os.getenv("AEGIS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="AEGIS_TEST_DATABASE_URL is not set"
)

SUPABASE = "https://project.supabase.co"
MIGRATIONS = Path(__file__).resolve().parents[1] / "supabase" / "migrations"
SIGNING_KEY = ec.generate_private_key(ec.SECP256R1())
WEBHOOK_SECRET = "hook"


def run(coroutine):
    return asyncio.run(coroutine)


async def sql(query, *args):
    connection = await asyncpg.connect(DATABASE_URL)
    try:
        return await connection.fetch(query, *args)
    finally:
        await connection.close()


@pytest.fixture(scope="module", autouse=True)
def schema():
    async def reset():
        connection = await asyncpg.connect(DATABASE_URL)
        await connection.execute(
            """
            drop schema if exists aegis cascade;
            create schema if not exists auth;
            create table if not exists auth.users (id uuid primary key);
            """
        )
        for path in sorted(MIGRATIONS.glob("*.sql")):
            await connection.execute(path.read_text(encoding="utf-8"))
        await connection.execute(
            """
            update aegis.plans set razorpay_plan_id = 'plan_' || id,
                price_minor = 99900, currency = 'INR' where id <> 'free'
            """
        )
        await connection.close()

    run(reset())


class Upstream:
    """Stands in for Supabase Auth, Gemini and Razorpay."""

    def __init__(self):
        self.requests = []
        self.gemini = lambda prompt: "VERDICT: SUPPORTED\nYes."
        self.subscription_status = "created"

    def calls(self, host):
        return [r for r in self.requests if r.url.host == host]

    def __call__(self, request):
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/jwks.json"):
            jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(SIGNING_KEY.public_key()))
            return httpx.Response(200, json={"keys": [{**jwk, "kid": "k1", "alg": "ES256"}]})
        if path.endswith("/interactions"):
            answer = self.gemini(json.loads(request.content)["input"])
            if isinstance(answer, list):  # Tool calls
                return httpx.Response(
                    200, json={"status": "requires_action", "steps": answer}
                )
            if isinstance(answer, int):
                return httpx.Response(answer, text="secret provider detail")
            note = {"type": "url_citation", "url": "https://news.in", "title": "News"}
            block = {"type": "text", "text": answer, "annotations": [note]}
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "steps": [{"type": "model_output", "content": [block]}],
                },
            )
        if path == "/v1/subscriptions":
            return httpx.Response(
                200,
                json={"id": f"sub_{uuid.uuid4().hex}", "short_url": "https://rzp.io/x"},
            )
        if path.startswith("/v1/subscriptions/"):
            return httpx.Response(200, json={"status": self.subscription_status})
        return httpx.Response(404)


@pytest.fixture
def upstream():
    return Upstream()


def settings(**changes):
    values = {
        "supabase_url": SUPABASE,
        "supabase_publishable_key": "sb_publishable_x",
        "database_url": DATABASE_URL,
        "gemini_api_key": "gemini-secret",
        "razorpay_key_id": "rzp",
        "razorpay_key_secret": "rzp-secret",
        "razorpay_webhook_secret": WEBHOOK_SECRET,
        "AEGIS_ARTIFACT_KEY": "artifact-secret",
        "AEGIS_EMBEDDED_WORKER": False,
        **changes,
    }
    return CloudSettings(_env_file=None, **values)


@pytest.fixture
def client(upstream):
    app = create_app(settings(), httpx.MockTransport(upstream))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def token(user_id, key=SIGNING_KEY, **changes):
    claims = {
        "sub": str(user_id),
        "aud": "authenticated",
        "iss": f"{SUPABASE}/auth/v1",
        "exp": time.time() + 600,
        "email": "owner@example.com",
        **changes,
    }
    return jwt.encode(claims, key, algorithm="ES256", headers={"kid": "k1"})


class Account:
    def __init__(self, client):
        self.client = client
        self.user_id = uuid.uuid4()
        run(sql("insert into auth.users values ($1)", self.user_id))
        self.headers = {"Authorization": f"Bearer {token(self.user_id)}"}
        created = client.post("/v1/workspaces", json={"name": "W"}, headers=self.headers)
        assert created.status_code == 201, created.text
        self.id = created.json()["id"]
        self.headers["X-Workspace-ID"] = self.id

    def call(self, method, path, **kwargs):
        return self.client.request(method, path, headers=self.headers, **kwargs)

    def used(self, metric):
        return self.call("GET", "/v1/usage").json()["metrics"][metric]["used"]

    def key(self):
        key = self.call("POST", "/v1/api-keys", json={"name": "k"}).json()["key"]
        return {"Authorization": f"Bearer {key}"}

    def set_plan(self, plan):
        run(sql("update aegis.workspaces set plan_id = $2 where id = $1", uuid.UUID(self.id), plan))

    def monitor(self, **changes):
        body = {
            "kind": "records",
            "name": "Orders",
            "rules": {"amount": {"type": "number", "min": 0}},
            "baseline": [{"amount": 100 + i % 10} for i in range(100)],
            **changes,
        }
        response = self.call("POST", "/v1/monitors", json=body)
        assert response.status_code == 201, response.text
        return response.json()["id"]


@pytest.fixture
def account(client):
    return Account(client)


# --- Authentication and isolation -------------------------------------------


def test_forged_and_expired_sessions_are_refused(client):
    user = uuid.uuid4()
    stranger = ec.generate_private_key(ec.SECP256R1())
    bad = [
        token(user, key=stranger),
        token(user, exp=time.time() - 60),
        token(user, aud="other"),
        token(user, iss="https://evil.example/auth/v1"),
        token(user, is_anonymous=True),
        jwt.encode({"sub": str(user)}, None, algorithm="none"),
        jwt.encode({"sub": str(user)}, "x" * 32, algorithm="HS256", headers={"kid": "k1"}),
        "garbage",
    ]
    for value in bad:
        response = client.get("/v1/workspaces", headers={"Authorization": f"Bearer {value}"})
        assert response.status_code == 401
    assert client.get("/v1/workspaces").status_code == 401


def test_unknown_key_ids_do_not_flood_the_auth_server(client, upstream):
    for i in range(20):
        value = jwt.encode({}, SIGNING_KEY, algorithm="ES256", headers={"kid": str(i)})
        client.get("/v1/workspaces", headers={"Authorization": f"Bearer {value}"})
    assert len(upstream.calls("project.supabase.co")) == 1


def test_workspaces_are_isolated(client):
    a, b = Account(client), Account(client)
    monitor = a.monitor()
    a.call("POST", f"/v1/monitors/{monitor}/records", json={"items": [{"data": {}}]})
    key_id = a.call("POST", "/v1/api-keys", json={"name": "k"}).json()["id"]

    assert b.call("GET", f"/v1/monitors/{monitor}").status_code == 404
    assert b.call("DELETE", f"/v1/monitors/{monitor}").status_code == 404
    assert b.call("DELETE", f"/v1/api-keys/{key_id}").status_code == 404
    items = {"items": [{"data": {}}]}
    assert b.call("POST", f"/v1/monitors/{monitor}/records", json=items).status_code == 404
    assert b.call("GET", "/v1/checks").json() == []
    assert b.call("GET", "/v1/monitors").json() == []
    assert len(a.call("GET", "/v1/checks").json()) == 1

    b.headers["X-Workspace-ID"] = a.id
    for path in ("usage", "monitors", "checks", "api-keys"):
        assert b.call("GET", f"/v1/{path}").status_code == 404


def test_one_owned_workspace_per_user(account):
    assert account.call("POST", "/v1/workspaces", json={"name": "2"}).status_code == 409


def test_api_key_lifecycle(client, account):
    created = account.call("POST", "/v1/api-keys", json={"name": "prod"}).json()
    headers = {"Authorization": f"Bearer {created['key']}"}
    assert client.get("/v1/monitors", headers=headers).status_code == 200

    # A leaked key must not be able to create keys or touch billing.
    assert client.get("/v1/api-keys", headers=headers).status_code == 403
    assert client.post("/v1/billing/cancel", headers=headers).status_code == 403
    stored = run(sql("select prefix, key_hash::text from aegis.api_keys"))
    assert created["key"] not in str(stored)
    assert created["key"] not in account.call("GET", "/v1/api-keys").text

    assert account.call("DELETE", f"/v1/api-keys/{created['id']}").status_code == 204
    assert client.get("/v1/monitors", headers=headers).status_code == 401


# --- Validators ---------------------------------------------------------------


def test_records_end_to_end(account):
    monitor = account.monitor()
    url = f"/v1/monitors/{monitor}"
    items = [
        {"id": "ok", "data": {"amount": 104}},
        {"id": "bad", "data": {"amount": -5}},
        {"id": "odd", "data": {"amount": 1e6}},
    ]
    response = account.call("POST", f"{url}/records", json={"items": items})
    assert [r["status"] for r in response.json()] == ["valid", "invalid", "unusual"]

    normal = [{"data": {"amount": 100 + i % 10}} for i in range(300)]
    account.call("POST", f"{url}/records", json={"items": normal})
    status = account.call("GET", url).json()
    assert status["drift"]["status"] == "stable"
    assert sum(h["total"] for h in status["hours"]) == 303
    assert sum(h["flagged"] for h in status["hours"]) == 2

    moved = [{"data": {"amount": 109}} for _ in range(600)]
    account.call("POST", f"{url}/records", json={"items": moved})
    assert account.call("GET", url).json()["drift"]["status"] == "drifted"

    checks = account.call("GET", "/v1/checks").json()
    assert {c["subject"] for c in checks} == {"bad", "odd"}
    older = account.call("GET", f"/v1/checks?before={checks[0]['id']}").json()
    assert older == checks[1:]
    assert account.used("records") == 903

    assert account.call("DELETE", url).status_code == 204
    assert account.call("GET", "/v1/checks").json() == []


def test_predictions_end_to_end(account):
    monitor = account.call(
        "POST",
        "/v1/monitors",
        json={
            "kind": "predictions",
            "name": "Churn",
            "classes": [0, 1],
            "baseline": [{"x": i % 10} for i in range(100)],
        },
    ).json()["id"]
    url = f"/v1/monitors/{monitor}/predictions"
    items = [
        {"id": "a", "features": {"x": 5}, "probabilities": [0.01, 0.99]},
        {"id": "b", "features": {"x": 5000}, "probabilities": [0.01, 0.99]},
    ]
    results = account.call("POST", url, json={"items": items}).json()
    assert [r["decision"] for r in results] == ["approve", "review"]
    assert results[0]["prediction"] == 1

    bad = [{"features": {}, "probabilities": [0.9, 0.9]}]
    assert account.call("POST", url, json={"items": bad}).status_code == 422
    assert account.used("predictions") == 2  # The refused batch is refunded
    assert account.call("POST", url.replace("predictions", "records"), json={"items": [{"data": {}}]}).status_code == 409


def test_claims(account, upstream):
    response = account.call("POST", "/v1/claims/verify", json={"text": "Water is wet"})
    [claim] = response.json()["claims"]
    assert claim["verdict"] == "supported"
    assert claim["sources"] == [{"url": "https://news.in", "title": "News"}]
    [request] = upstream.calls("generativelanguage.googleapis.com")
    sent = json.loads(request.content)
    assert sent["tools"] == [{"type": "google_search"}]
    assert sent["store"] is False
    assert request.headers["x-goog-api-key"] == "gemini-secret"
    assert account.call("GET", "/v1/checks").json()[0]["outcome"] == "supported"


def test_claims_are_private_to_the_person_who_asked(client, account, upstream):
    account.call("POST", "/v1/claims/verify", json={"text": "Water is wet"})
    [check] = account.call("GET", "/v1/checks").json()
    assert "search_suggestions_html" not in check["details"]

    key = account.call("POST", "/v1/api-keys", json={"name": "k"}).json()["key"]
    headers = {"Authorization": f"Bearer {key}"}
    assert client.get("/v1/checks", headers=headers).json() == []
    before = len(upstream.requests)
    response = client.post(
        "/v1/claims/verify", json={"text": "Water is wet"}, headers=headers
    )
    assert response.status_code == 403
    assert len(upstream.requests) == before


def test_answer_is_split_and_only_checked_claims_are_charged(account, upstream):
    def answer(prompt):
        if prompt.startswith("List"):
            return '["one", "two", "three"]'
        return 400 if '"two"' in prompt else "VERDICT: MIXED\nPartly."

    upstream.gemini = answer
    response = account.call(
        "POST", "/v1/claims/verify", json={"text": "Long text", "mode": "answer"}
    )
    assert [c["claim"] for c in response.json()["claims"]] == ["one", "three"]
    assert response.json()["failed"] == ["two"]
    assert account.used("claims") == 2


def test_provider_failure_is_refunded_and_not_disclosed(account, upstream):
    upstream.gemini = lambda prompt: 403
    response = account.call("POST", "/v1/claims/verify", json={"text": "Water is wet"})
    assert response.status_code == 502
    assert "secret" not in response.text
    assert account.used("claims") == 0


# --- Limits -------------------------------------------------------------------


def test_quota_and_daily_cap(upstream):
    app = create_app(settings(AEGIS_DAILY_CLAIMS_CAP=0), httpx.MockTransport(upstream))
    with TestClient(app) as client:
        account = Account(client)
        body = {"text": "Water is wet"}
        assert account.call("POST", "/v1/claims/verify", json=body).status_code == 503
        assert account.used("claims") == 0

        monitor = account.monitor()
        run(sql("update aegis.usage_counters set used = 0"))
        run(
            sql(
                """
                insert into aegis.usage_counters
                values ($1, date_trunc('month', now() at time zone 'utc')::date, 'records', 9999)
                """,
                uuid.UUID(account.id),
            )
        )
        url = f"/v1/monitors/{monitor}/records"
        one, two = ({"items": [{"data": {"amount": 1}}] * n} for n in (1, 2))
        assert account.call("POST", url, json=two).status_code == 402
        assert account.call("POST", url, json=one).status_code == 200
        assert account.call("POST", url, json=one).status_code == 402


def test_monitor_limit(account):
    account.monitor()
    account.monitor()
    body = {"kind": "records", "name": "3", "rules": {"a": {"type": "number"}}}
    assert account.call("POST", "/v1/monitors", json=body).status_code == 402


def test_concurrent_batches_are_counted_exactly(client, upstream):
    account = Account(client)
    account.set_plan("pro")
    monitor = account.monitor()

    async def hammer():
        app = create_app(settings(), httpx.MockTransport(upstream))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as http,
        ):
            items = {"items": [{"data": {"amount": 95 + i}} for i in range(20)]}
            responses = await asyncio.gather(
                *(
                    http.post(
                        f"/v1/monitors/{monitor}/records",
                        json=items,
                        headers=account.headers,
                    )
                    for _ in range(400)
                )
            )
            return [r.status_code for r in responses]

    codes = run(hammer())
    # The plan allows 300 requests a minute. A minute may end meanwhile.
    assert set(codes) == {200, 429}
    accepted = codes.count(200)
    assert accepted >= 300
    assert account.used("records") == accepted * 20
    status = account.call("GET", f"/v1/monitors/{monitor}").json()
    assert sum(h["total"] for h in status["hours"]) == accepted * 20


def test_invalid_input_is_explained(account):
    response = account.call("POST", "/v1/monitors", json={"kind": "records", "name": "x"})
    assert response.status_code == 422
    assert "Provide rules" in response.json()["error"]["message"]


# --- Billing ------------------------------------------------------------------


def webhook(client, subscription, status, at, event_id=None, secret=WEBHOOK_SECRET):
    body = json.dumps(
        {
            "event": f"subscription.{status}",
            "created_at": at,
            "payload": {
                "subscription": {
                    "entity": {"id": subscription, "status": status, "current_end": at + 100}
                }
            },
        }
    ).encode()
    signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post(
        "/webhooks/razorpay",
        content=body,
        headers={
            "X-Razorpay-Signature": signature,
            "X-Razorpay-Event-Id": event_id or uuid.uuid4().hex,
        },
    ).status_code


def subscribe(account, plan="pro"):
    response = account.call("POST", "/v1/billing/checkout", json={"plan_id": plan})
    assert response.status_code == 200, response.text
    [row] = run(
        sql(
            "select id from aegis.subscriptions where workspace_id = $1 and status = 'created'",
            uuid.UUID(account.id),
        )
    )
    return row["id"]


def plan_of(account):
    return account.call("GET", "/v1/usage").json()["plan"]["id"]


def test_subscription_lifecycle(client, account):
    subscription = subscribe(account)
    assert plan_of(account) == "free"  # Opening a checkout grants nothing
    assert webhook(client, subscription, "active", 100, secret="wrong") == 400
    assert plan_of(account) == "free"

    assert webhook(client, subscription, "authenticated", 100) == 200
    assert plan_of(account) == "free"
    assert webhook(client, subscription, "active", 200) == 200
    assert plan_of(account) == "pro"
    again = account.call("POST", "/v1/billing/checkout", json={"plan_id": "business"})
    assert again.status_code == 409

    assert webhook(client, subscription, "pending", 300) == 200
    assert plan_of(account) == "pro"
    assert webhook(client, subscription, "halted", 400) == 200
    assert plan_of(account) == "free"
    assert webhook(client, subscription, "active", 350) == 200  # Arrives late
    assert plan_of(account) == "free"

    assert webhook(client, subscription, "active", 500) == 200
    assert account.call("POST", "/v1/billing/cancel").status_code == 204
    assert plan_of(account) == "pro"  # Until the paid period ends
    assert webhook(client, subscription, "cancelled", 600) == 200
    assert webhook(client, subscription, "active", 700) == 200
    assert plan_of(account) == "free"
    subscribe(account)  # A new subscription is possible again


def test_repeated_events_are_applied_once(client, account):
    subscription = subscribe(account)
    for _ in range(3):
        assert webhook(client, subscription, "active", 100, event_id=f"e-{account.id}") == 200
    rows = run(sql("select * from aegis.billing_events where id = $1", f"e-{account.id}"))
    assert len(rows) == 1


def test_abandoned_checkout_cannot_lead_to_two_subscriptions(account, upstream):
    subscribe(account, "pro")
    calls = len(upstream.calls("api.razorpay.com"))
    subscribe(account, "pro")  # Same plan: the open checkout is reused
    assert len(upstream.calls("api.razorpay.com")) == calls
    subscribe(account, "business")  # The first one is cancelled at Razorpay
    assert any(r.url.path.endswith("/cancel") for r in upstream.requests)

    upstream.subscription_status = "authenticated"  # Paid, webhook still on its way
    response = account.call("POST", "/v1/billing/checkout", json={"plan_id": "pro"})
    assert response.status_code == 409


# --- Solutions -------------------------------------------------------------------


def run_worker(upstream, watch=False):
    """Run all due jobs, as the background worker does."""

    async def work():
        config = settings()
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http,
            await create_pool(config) as pool,
        ):
            worker = Worker(config, pool, http)
            try:
                if watch:
                    await worker.watch()
                while await worker.run_one():
                    pass
            finally:
                worker._stop_processes()

    run(work())


def train_model(account, upstream, name="fraud", **options):
    body = {
        "name": name,
        "rows": sample(name)[:1500],
        "options": {"target": "label", "costly_outcome": "fraud", **options},
    }
    created = account.call("POST", "/v1/models", json=body)
    assert created.status_code == 202, created.text
    run_worker(upstream)
    model = account.call("GET", f"/v1/models/{created.json()['id']}").json()
    return model


SUSPICIOUS = {
    "transaction_id": "X1", "sent_at": "2026-05-01T01:00:00+00:00", "amount": 90000.0,
    "hour": 2, "payments_last_hour": 9, "new_device": "yes", "method": "card",
    "account_age_days": 3, "label": "genuine",
}


def test_model_lifecycle(client, account, upstream):
    model = train_model(account, upstream)
    assert model["status"] == "ready", model["problem"]
    assert model["report"]["metrics"]["auc"] > 0.95
    url = f"/v1/models/{model['id']}"

    normal = sample("fraud")[1600]
    items = [{"id": "s", "data": SUSPICIOUS}, {"id": "n", "data": normal}]
    results = client.post(f"{url}/score", json={"items": items}, headers=account.key())
    by_id = {r["id"]: r for r in results.json()}
    assert by_id["s"]["prediction"] == "fraud"
    assert by_id["s"]["decision"] != "approve"

    [case] = [
        c for c in account.call("GET", "/v1/checks?open_only=true").json()
        if c["subject"] == "s"
    ]
    assert case["item"]["amount"] == 90000.0
    assert "label" not in case["item"]  # The given outcome is not shown

    resolve = f"/v1/checks/{case['id']}/resolve"
    wrong = {"resolution": "problem", "actual": "theft"}
    assert account.call("POST", resolve, json=wrong).status_code == 422
    right = {"resolution": "problem", "actual": "fraud"}
    assert client.post(resolve, json=right, headers=account.key()).status_code == 403
    assert account.call("POST", resolve, json=right).status_code == 204
    open_cases = account.call("GET", "/v1/checks?open_only=true").json()
    assert case["id"] not in [c["id"] for c in open_cases]

    # Retraining adds the review and leaves the current model alone.
    retrained = account.call("POST", f"{url}/retrain").json()
    run_worker(upstream)
    second = account.call("GET", f"/v1/models/{retrained['id']}").json()
    assert second["status"] == "ready"
    assert second["parent_id"] == model["id"] and second["n_reviewed"] == 1
    assert account.call("GET", url).json()["status"] == "ready"

    # Hosted models have their own limit and page.
    assert account.call("GET", "/v1/monitors").json() == []
    assert account.call("DELETE", f"/v1/monitors/{model['monitor_id']}").status_code == 404
    assert account.call("POST", f"{url}/retrain").status_code == 402
    assert account.call("DELETE", url).status_code == 204
    assert account.call("GET", f"/v1/monitors/{model['monitor_id']}").status_code == 404


def test_goal_can_be_changed(account, upstream):
    model = train_model(account, upstream)
    url = f"/v1/models/{model['id']}"
    body = {"items": [{"data": sample("fraud")[1600]}]}
    assert model["goal"] == 0.95
    for goal, expected in ((None, "review"), (0.8, "approve")):
        assert account.call("PATCH", url, json={"goal": goal}).status_code == 204
        assert account.call("GET", url).json()["goal"] == goal
        [result] = account.call("POST", f"{url}/score", json=body).json()
        assert result["decision"] == expected
        assert result["risk"] < 0.1
    assert account.call("PATCH", url, json={"goal": 0.123}).status_code == 422


def test_failed_training_is_explained_and_refunded(account, upstream):
    model = train_model(account, upstream, target="method", costly_outcome="cash")
    assert model["status"] == "failed"
    assert "cash" in model["problem"]
    assert account.used("trainings") == 0
    score = account.call(
        "POST", f"/v1/models/{model['id']}/score", json={"items": [{"data": {}}]}
    )
    assert score.status_code == 409


def test_altered_models_are_never_loaded(account, upstream, tmp_path):
    model = train_model(account, upstream)
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return open, (str(marker), "w")

    buffer = io.BytesIO()
    joblib.dump(Payload(), buffer)
    run(sql("update aegis.models set artifact = $2 where id = $1", uuid.UUID(model["id"]), buffer.getvalue()))
    score = account.call(
        "POST", f"/v1/models/{model['id']}/score", json={"items": [{"data": {}}]}
    )
    assert score.status_code == 409
    assert not marker.exists()


def test_models_and_cases_are_isolated(client, upstream):
    a, b = Account(client), Account(client)
    model = train_model(a, upstream)
    url = f"/v1/models/{model['id']}"
    a.call("POST", f"{url}/score", json={"items": [{"data": SUSPICIOUS}]})
    [case] = a.call("GET", "/v1/checks").json()
    scoring = {"items": [{"data": {}}]}
    for method, path, body in (
        ("GET", url, None),
        ("DELETE", url, None),
        ("PATCH", url, {"goal": 0.8}),
        ("POST", f"{url}/score", scoring),
        ("POST", f"{url}/retrain", None),
        ("POST", f"/v1/checks/{case['id']}/resolve", {"resolution": "fine"}),
        ("POST", f"/v1/checks/{case['id']}/investigate", None),
    ):
        assert b.call(method, path, json=body).status_code == 404, path


def call_tool(name, **arguments):
    return {"type": "function_call", "id": name, "name": name, "arguments": arguments}


def test_agent_investigates_with_tools(account, upstream):
    model = train_model(account, upstream, sensitive=["method"])
    account.call(
        "POST", f"/v1/models/{model['id']}/score", json={"items": [{"data": SUSPICIOUS}]}
    )
    [case] = account.call("GET", "/v1/checks").json()
    seen = []

    def agent(conversation):
        seen.append(conversation)
        turn = len(seen)
        if turn == 1:
            return [
                {"type": "thought", "signature": "s"},
                call_tool("normal_values", field="amount"),
                call_tool("similar_cases", field="new_device"),
                call_tool("what_if", field="payments_last_hour", value="0"),
                call_tool("recent_activity"),
                call_tool("normal_values", field="method"),
                call_tool("delete_everything"),
            ]
        if turn == 2:
            return [call_tool("submit_finding", assessment="guilty", summary="x", evidence=["y"])]
        return [
            call_tool(
                "submit_finding", assessment="likely_problem", summary="High amount.",
                evidence=["90000 against an average of about 1500"],
            )
        ]

    upstream.gemini = agent
    response = account.call("POST", f"/v1/checks/{case['id']}/investigate")
    assert response.status_code == 200, response.text
    assert response.json()["assessment"] == "likely_problem"
    assert len(response.json()["steps"]) == 6

    prompt = seen[0][0]["content"][0]["text"]
    assert "90000" in prompt and '"method"' not in prompt  # Sensitive column

    results = {
        (r["call_id"], i): json.loads(r["result"][0]["text"])
        for i, r in enumerate(seen[1]) if r["type"] == "function_result"
    }
    answers = [results[key] for key in sorted(results, key=lambda key: key[1])]
    assert answers[0]["average"] > 0
    assert answers[1]["flagged_before"] == 0
    assert answers[2]["now"]["prediction"] == "fraud" and "with_change" in answers[2]
    assert answers[3]["checked"] == 1
    assert "no such field" in answers[4]["error"]
    assert "no tool" in answers[5]["error"]
    assert seen[1][1] == {"type": "thought", "signature": "s"}  # Returned unchanged
    # The first finding was invalid, so the agent was asked again.
    assert "Invalid finding" in seen[2][-1]["result"][0]["text"]

    [stored] = account.call("GET", "/v1/checks").json()
    assert stored["finding"]["summary"] == "High amount."
    assert stored["resolution"] is None  # The agent does not decide


def test_agent_that_never_finishes_is_stopped_and_refunded(account, upstream):
    monitor = account.monitor()
    account.call(
        "POST", f"/v1/monitors/{monitor}/records", json={"items": [{"data": {"amount": -1}}]}
    )
    [case] = account.call("GET", "/v1/checks").json()
    turns = []
    upstream.gemini = lambda c: turns.append(1) or [call_tool("recent_activity")]
    response = account.call("POST", f"/v1/checks/{case['id']}/investigate")
    assert response.status_code == 502
    assert len(turns) == 8
    assert account.used("investigations") == 0


def test_file_check_and_monitor(client, account):
    rows = sample("orders")
    result = account.call("POST", "/v1/files/check", json={"rows": rows}).json()
    assert result["rows_with_problems"] == 8
    found = {(p["row"], p["column"]) for p in result["problems"]}
    assert {(21, "price"), (56, "email"), (91, "quantity"), (211, "city")} <= found

    created = account.call("POST", "/v1/files/monitor", json={"name": "O", "rows": rows})
    url = f"/v1/monitors/{created.json()['id']}/records"
    good = {**rows[0], "order_id": "new"}
    items = [{"data": good}, {"data": {**good, "city": "Pnue"}}, {"data": {**good, "price": -1}}]
    results = account.call("POST", url, json={"items": items}).json()
    assert [r["status"] for r in results] == ["valid", "invalid", "invalid"]

    page = client.get("/v1/samples/lending")
    assert page.text.startswith("application_id,")
    assert client.get("/v1/samples/..%2Fapp").status_code == 404


ANSWER = {
    "id": "a1",
    "question": "When is support open?",
    "answer": "Support is open on Sundays and gives you a free phone.",
    "sources": ["Support is open Monday to Friday from 9:00 to 18:00."],
}


def test_answers_are_checked_without_storing_them(client, account):
    good = {"answer": "Support is open Monday to Friday.", "sources": ANSWER["sources"]}
    body = {"items": [ANSWER, good, {"answer": "Hello"}]}
    response = client.post("/v1/answers/check", json=body, headers=account.key())
    bad, fine, unchecked = response.json()
    assert bad["decision"] in ("review", "reject") and bad["sentences"][0]["reasons"]
    assert (fine["decision"], unchecked["decision"]) == ("approve", "unchecked")
    assert account.used("answers") == 3
    assert account.call("GET", "/v1/checks").json() == []
    long = {"items": [{"answer": "a", "sources": ["b" * 2_000_001]}]}
    assert account.call("POST", "/v1/answers/check", json=long).status_code == 413
    for wrong in ({"items": []}, {"items": [{"answer": ""}]}, {"items": [good], "strictness": "x"}):
        assert account.call("POST", "/v1/answers/check", json=wrong).status_code == 422


def answer_monitor(account):
    created = account.call("POST", "/v1/monitors", json={"kind": "answers", "name": "Bot"})
    assert created.status_code == 201, created.text
    return f"/v1/monitors/{created.json()['id']}"


def test_flagged_answers_wait_for_review_without_private_numbers(account, upstream):
    url = answer_monitor(account)
    leak = {"id": "a2", "answer": "The card is 4111 1111 1111 1111.", "question": "Card?"}
    results = account.call("POST", f"{url}/answers", json={"items": [ANSWER, leak]}).json()
    assert results[1]["decision"] == "reject"
    assert account.call("POST", f"{url}/records", json={"items": [{"data": {}}]}).status_code == 409

    second, first = account.call("GET", "/v1/checks?open_only=true").json()
    assert first["subject"] == "a1" and "Sundays" in " ".join(first["details"]["reasons"])
    assert first["item"]["sources"] == ANSWER["sources"][0]
    assert "4111" not in json.dumps(second)

    seen = []

    def gemini(conversation):
        seen.append(conversation)
        return [call_tool("submit_finding", assessment="likely_problem", summary="S", evidence=["E"])]

    upstream.gemini = gemini
    finding = account.call("POST", f"/v1/checks/{first['id']}/investigate")
    assert finding.status_code == 200, finding.text
    assert "Monday to Friday" in json.dumps(seen[0])
    done = account.call("POST", f"/v1/checks/{first['id']}/resolve", json={"resolution": "problem"})
    assert done.status_code == 204


def test_worse_answers_are_noticed_and_reported_once(account, upstream, monkeypatch):
    public_dns(monkeypatch)
    account.call("POST", "/v1/alert-channels", json={"kind": "webhook", "url": "https://hooks.example/q"})
    url = answer_monitor(account)
    good = {**ANSWER, "answer": "Support is open Monday to Friday."}
    assert account.call("GET", url).json()["drift"]["waiting_for"] == "history"
    account.call("POST", f"{url}/answers", json={"items": [good] * 150})
    for table in ("monitor_hours", "monitor_bins"):
        run(sql(f"update aegis.{table} set hour = hour - interval '3 days'"))
    account.call("POST", f"{url}/answers", json={"items": [good] * 120})
    status = account.call("GET", url).json()
    assert status["drift"]["status"] == "stable" and not status["quality"]["worse"]

    account.call("POST", f"{url}/answers", json={"items": [ANSWER] * 100})
    status = account.call("GET", url).json()
    assert status["drift"]["status"] == "drifted" and status["quality"]["worse"]
    for _ in range(2):
        run(sql("update aegis.monitors set drift_checked_at = null"))
        run_worker(upstream, watch=True)
    events = [json.loads(r.content)["event"] for r in upstream.calls("93.184.216.34")]
    assert events.count("quality_dropped") == 1 and "drift_detected" not in events


def public_dns(monkeypatch, address="93.184.216.34"):
    async def resolve(host):
        return address

    monkeypatch.setattr(alerts, "_public_address", resolve)


def test_alerts_are_signed_grouped_and_limited(account, upstream, monkeypatch):
    public_dns(monkeypatch)
    channel = account.call(
        "POST", "/v1/alert-channels", json={"kind": "webhook", "url": "https://hooks.example/a?b=1"}
    ).json()
    monitor = account.monitor()
    url = f"/v1/monitors/{monitor}/records"
    bad = {"items": [{"data": {"amount": -1}}] * 3}
    account.call("POST", url, json=bad)
    run_worker(upstream, watch=True)
    account.call("POST", url, json=bad)
    run_worker(upstream, watch=True)  # Within 15 minutes: no second alert

    sent = upstream.calls("93.184.216.34")
    assert len(sent) == 1
    [request] = sent
    assert request.headers["host"] == "hooks.example"
    assert request.extensions["sni_hostname"] == "hooks.example"
    assert json.loads(request.content)["flagged"] == 3
    expected = hmac.new(
        channel["secret"].encode(),
        request.headers["x-aegis-timestamp"].encode() + b"." + request.content,
        hashlib.sha256,
    ).hexdigest()
    assert request.headers["x-aegis-signature"] == expected


def test_drift_alert_is_sent_once(account, upstream, monkeypatch):
    public_dns(monkeypatch)
    account.call("POST", "/v1/alert-channels", json={"kind": "webhook", "url": "https://hooks.example/d"})
    monitor = account.monitor()
    items = {"items": [{"data": {"amount": 109}}] * 300}
    account.call("POST", f"/v1/monitors/{monitor}/records", json=items)
    for _ in range(2):
        run(sql("update aegis.monitors set drift_checked_at = null"))
        run_worker(upstream, watch=True)
    [request] = upstream.calls("93.184.216.34")
    assert json.loads(request.content)["fields"] == ["amount"]


@pytest.mark.parametrize(
    "url",
    ["http://example.com", "https://user@example.com", "https://example.com:8443", "ftp://x", ""],
)
def test_bad_webhook_addresses_are_refused(account, url):
    body = {"kind": "webhook", "url": url}
    assert account.call("POST", "/v1/alert-channels", json=body).status_code == 422


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "[::1]", "[::ffff:127.0.0.1]", "localhost"]
)
def test_webhooks_cannot_reach_internal_addresses(account, upstream, host):
    body = {"kind": "webhook", "url": f"https://{host}/"}
    channel = account.call("POST", "/v1/alert-channels", json=body).json()
    before = len(upstream.requests)
    response = account.call("POST", f"/v1/alert-channels/{channel['id']}/test")
    assert response.status_code == 502
    assert len(upstream.requests) == before


def test_email_alerts_go_only_to_the_owner(client, account, upstream, monkeypatch):
    assert account.call("POST", "/v1/alert-channels", json={"kind": "email"}).status_code == 503
    sent = []
    monkeypatch.setattr(alerts, "_send_email", lambda s, to, subject, text: sent.append((to, subject)))
    app = create_app(
        settings(smtp_host="smtp", smtp_from="a@b.co"), httpx.MockTransport(upstream)
    )
    with TestClient(app) as mail_client:
        account.client = mail_client
        channel = account.call(
            "POST", "/v1/alert-channels", json={"kind": "email", "url": "victim@example.com"}
        ).json()
        assert channel["target"] == "owner@example.com"
        account.call("POST", f"/v1/alert-channels/{channel['id']}/test")
    assert sent == [("owner@example.com", "AegisAI test alert")]


def test_jobs_run_once_and_survive_a_crash(account):
    async def claim():
        pool = await create_pool(settings())
        async with pool:
            await pool.execute("delete from aegis.jobs")
            await pool.executemany(
                "insert into aegis.jobs (workspace_id, kind, payload) values ($1, 'alert', $2)",
                [(uuid.UUID(account.id), {"n": n}) for n in range(20)],
            )
            rows = await asyncio.gather(
                *(pool.fetchrow("select * from aegis.next_job()") for _ in range(30))
            )
            taken = sorted(row["payload"]["n"] for row in rows if row)
            await pool.execute("update aegis.jobs set run_at = now()")  # The lease ended
            again = await pool.fetchrow("select * from aegis.next_job()")
            await pool.execute("delete from aegis.jobs")
            return taken, again["attempts"]

    assert run(claim()) == (list(range(20)), 2)


# --- Operations -----------------------------------------------------------------


def test_tables_are_closed_to_supabase_clients():
    rows = run(
        sql(
            """
            select count(*) filter (where relrowsecurity) as secured, count(*) as total
            from pg_class where relnamespace = 'aegis'::regnamespace and relkind = 'r'
            """
        )
    )
    assert rows[0]["secured"] == rows[0]["total"] == 16
    [row] = run(sql("select has_schema_privilege('public', 'aegis', 'usage') as open"))
    assert row["open"] is False


def test_dashboard_and_headers(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "script-src" not in page.headers["content-security-policy"]
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert "gemini-secret" not in client.get("/config.json").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/ready").status_code == 200


def test_purge(account):
    run(sql("update aegis.checks set created_at = now() - interval '1 year'"))
    run(sql("select aegis.purge()"))
    [row] = run(sql("select count(*) as n from aegis.checks"))
    assert row["n"] == 0
