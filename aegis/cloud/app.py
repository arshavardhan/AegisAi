"""
AegisAI Cloud HTTP application.

The service keeps no state of its own: accounts, quotas, histograms and
subscriptions live in Postgres, so any number of instances can run behind a
load balancer.
"""

# No "from __future__ import annotations" here: FastAPI could not resolve the
# dependency aliases defined inside create_app.

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import asyncpg
import httpx
from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from aegis.api.middleware import RequestGuardMiddleware
from aegis.cloud import db
from aegis.cloud.agent import Investigator
from aegis.cloud.answers import (
    MAX_REQUEST_CHARS,
    AnswerItem,
    AnswerMonitorConfig,
    AnswerResult,
    flagged_answer,
    monitor_health,
    text_length,
    validate_answers,
)
from aegis.cloud.auth import (
    KEY_PREFIX,
    Principal,
    SessionVerifier,
    new_api_key,
    principal_from_api_key,
    principal_from_membership,
    unauthorized,
)
from aegis.cloud.billing import Billing
from aegis.cloud.claims import (
    MAX_CLAIM_CHARS,
    ClaimChecker,
    ClaimResult,
    Gemini,
    ProviderError,
)
from aegis.cloud.errors import ApiError
from aegis.cloud.models import ModelStore
from aegis.cloud.monitors import (
    PredictionItem,
    PredictionMonitorConfig,
    PredictionResult,
    RecordItem,
    RecordMonitorConfig,
    RecordResult,
    compile_config,
    validate_predictions,
    validate_records,
)
from aegis.cloud.profiles import drift_report
from aegis.cloud.settings import STATIC_DIR, CloudSettings
from aegis.cloud.solutions import Dependencies, add_solution_routes
from aegis.cloud.worker import Worker
from aegis.core.exceptions import AegisError
from aegis.version import __version__

logger = logging.getLogger("aegis.cloud")

MAX_API_KEYS = 20


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


Name = Annotated[str, Field(min_length=1, max_length=80)]


class WorkspaceCreate(Strict):
    name: Name


class ApiKeyCreate(Strict):
    name: Name


class ClaimRequest(Strict):
    text: str = Field(min_length=3, max_length=20000)
    mode: Literal["claim", "answer"] = Field(
        default="claim",
        description="'answer' first splits a longer AI answer into claims",
    )
    max_claims: int = Field(default=5, ge=1, le=10)


class ClaimResponse(BaseModel):
    claims: list[ClaimResult]
    #: Claims that could not be checked. They are not charged.
    failed: list[str]


class PredictionMonitorCreate(PredictionMonitorConfig):
    kind: Literal["predictions"]
    name: Name


class RecordMonitorCreate(RecordMonitorConfig):
    kind: Literal["records"]
    name: Name


class AnswerMonitorCreate(AnswerMonitorConfig):
    kind: Literal["answers"]
    name: Name


MonitorCreate = Annotated[
    PredictionMonitorCreate | RecordMonitorCreate | AnswerMonitorCreate,
    Field(discriminator="kind"),
]


class AnswerBatch(Strict):
    items: list[AnswerItem] = Field(min_length=1)


class AnswerCheck(AnswerBatch, AnswerMonitorConfig):
    pass


class PredictionBatch(Strict):
    items: list[PredictionItem] = Field(min_length=1)


class RecordBatch(Strict):
    items: list[RecordItem] = Field(min_length=1)


class CheckoutRequest(Strict):
    plan_id: str


def _error(
    status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status, headers
    )


def create_app(
    settings: CloudSettings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the application.

    Args:
        settings: Configuration; read from the environment if omitted.
        transport: Replaces outgoing HTTP, for tests.
    """
    config = settings if settings is not None else CloudSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with (
            httpx.AsyncClient(transport=transport) as http,
            await db.create_pool(config) as pool,
        ):
            app.state.pool = pool
            app.state.http = http
            app.state.sessions = SessionVerifier(config.auth_url, http)
            gemini = Gemini(config, http)
            app.state.claims = ClaimChecker(gemini)
            app.state.agent = Investigator(gemini, pool)
            app.state.models = ModelStore(config, pool)
            app.state.billing = Billing(config, http, pool)
            worker = (
                asyncio.create_task(Worker(config, pool, http).run())
                if config.embedded_worker
                else None
            )
            try:
                yield
            finally:
                if worker is not None:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)

    app = FastAPI(title="AegisAI Cloud", version=__version__, lifespan=lifespan)
    app.add_middleware(RequestGuardMiddleware, max_body_bytes=config.max_body_bytes)

    content_security_policy = "; ".join(
        [
            "default-src 'self'",
            f"connect-src 'self' {config.supabase_url.rstrip('/')}",
            # Google's search suggestions, shown in a sandboxed frame, bring
            # their own styles and images.
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' https: data:",
            "object-src 'none'",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.path not in ("/docs", "/redoc"):
            response.headers["Content-Security-Policy"] = content_security_policy
        if request.url.path.startswith("/v1/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # --- Errors ------------------------------------------------------------

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.headers)

    @app.exception_handler(AegisError)
    async def on_aegis_error(_: Request, exc: AegisError) -> JSONResponse:
        return _error(422, "invalid_input", str(exc))

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"] if part != "body")
        return _error(422, "invalid_input", f"{where}: {first['msg']}".lstrip(": "))

    async def on_database_down(_: Request, exc: Exception) -> JSONResponse:
        logger.error("Database unavailable: %r", exc)
        return _error(503, "unavailable", "Temporarily unavailable. Try again.")

    for error_type in (
        asyncpg.PostgresConnectionError,
        asyncpg.InsufficientResourcesError,
        asyncpg.InvalidAuthorizationSpecificationError,
        asyncpg.InterfaceError,
        asyncio.TimeoutError,
        TimeoutError,
        ConnectionError,
    ):
        app.add_exception_handler(error_type, on_database_down)

    # --- Who is calling ----------------------------------------------------

    def get_pool() -> asyncpg.Pool:
        return app.state.pool

    Pool = Annotated[asyncpg.Pool, Depends(get_pool)]

    def bearer_token(authorization: str | None = Header(default=None)) -> str:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise unauthorized("Send an API key as 'Authorization: Bearer <key>'.")
        return token

    Token = Annotated[str, Depends(bearer_token)]

    async def current_user(token: Token) -> uuid.UUID:
        user_id, _ = await app.state.sessions.user(token)
        return user_id

    User = Annotated[uuid.UUID, Depends(current_user)]

    async def current_principal(
        token: Token,
        pool: Pool,
        x_workspace_id: uuid.UUID | None = Header(default=None),
    ) -> Principal:
        if token.startswith(KEY_PREFIX):
            return await principal_from_api_key(pool, token)
        user_id, email = await app.state.sessions.user(token)
        if x_workspace_id is None:
            raise ApiError(400, "no_workspace", "Send the X-Workspace-ID header.")
        return await principal_from_membership(
            pool, user_id, x_workspace_id, email
        )

    Caller = Annotated[Principal, Depends(current_principal)]

    async def current_owner(caller: Caller) -> Principal:
        # API keys must not be able to create more keys or change the plan.
        if caller.role != "owner":
            raise ApiError(403, "forbidden", "Only the workspace owner can do this.")
        return caller

    Owner = Annotated[Principal, Depends(current_owner)]

    # --- Health and public configuration -----------------------------------

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["Health"])
    async def ready(pool: Pool) -> dict[str, str]:
        await pool.fetchval("select count(*) from aegis.plans")
        return {"status": "ready"}

    @app.get("/config.json", include_in_schema=False)
    async def public_config() -> dict[str, Any]:
        return {
            "supabaseUrl": config.supabase_url,
            "supabaseKey": config.supabase_publishable_key,
            "claimsEnabled": config.gemini_api_key is not None,
            "trainingEnabled": config.artifact_key is not None,
            "emailEnabled": config.email_enabled,
        }

    # --- Workspaces and keys -----------------------------------------------

    @app.get("/v1/workspaces", tags=["Workspace"])
    async def list_workspaces(user: User, pool: Pool) -> list[dict[str, Any]]:
        rows = await pool.fetch(
            """
            select w.id, w.name, m.role
            from aegis.members m join aegis.workspaces w on w.id = m.workspace_id
            where m.user_id = $1 order by w.created_at
            """,
            user,
        )
        return [dict(row) for row in rows]

    @app.post("/v1/workspaces", status_code=201, tags=["Workspace"])
    async def create_workspace(
        body: WorkspaceCreate, user: User, pool: Pool
    ) -> dict[str, Any]:
        try:
            async with pool.acquire() as connection, connection.transaction():
                workspace_id = await connection.fetchval(
                    "insert into aegis.workspaces (name) values ($1) returning id",
                    body.name,
                )
                await connection.execute(
                    """
                    insert into aegis.members (workspace_id, user_id, role)
                    values ($1, $2, 'owner')
                    """,
                    workspace_id,
                    user,
                )
        except asyncpg.UniqueViolationError as exc:
            raise ApiError(409, "exists", "You already own a workspace.") from exc
        except asyncpg.ForeignKeyViolationError as exc:
            # The account was deleted while its session was still valid.
            raise unauthorized("This account no longer exists.") from exc
        return {"id": workspace_id, "name": body.name, "role": "owner"}

    @app.get("/v1/usage", tags=["Workspace"])
    async def usage(caller: Caller, pool: Pool) -> dict[str, Any]:
        """Plan, quota use this month, and subscription state."""
        row = await pool.fetchrow(
            """
            select p.*, s.status, s.current_end, s.cancel_at_cycle_end
            from aegis.workspaces w
            join aegis.plans p on p.id = w.plan_id
            left join aegis.subscriptions s on s.workspace_id = w.id
                and s.status in ('authenticated', 'active', 'pending', 'halted', 'paused')
            where w.id = $1
            """,
            caller.workspace_id,
        )
        used = await pool.fetch(
            """
            select metric, used from aegis.usage_counters
            where workspace_id = $1
              and period = date_trunc('month', now() at time zone 'utc')::date
            """,
            caller.workspace_id,
        )
        by_metric = {item["metric"]: item["used"] for item in used}
        return {
            "plan": {"id": row["id"], "name": row["name"]},
            "requests_per_minute": row["requests_per_minute"],
            "max_monitors": row["max_monitors"],
            "max_models": row["max_models"],
            "metrics": {
                metric: {
                    "used": by_metric.get(metric, 0),
                    "quota": row[f"{metric}_quota"],
                }
                for metric in db.METRICS
            },
            "subscription": None
            if row["status"] is None
            else {
                "status": row["status"],
                "current_end": row["current_end"],
                "cancel_at_cycle_end": row["cancel_at_cycle_end"],
            },
        }

    @app.get("/v1/api-keys", tags=["Workspace"])
    async def list_api_keys(owner: Owner, pool: Pool) -> list[dict[str, Any]]:
        rows = await pool.fetch(
            """
            select id, name, prefix, created_at, last_used_at
            from aegis.api_keys
            where workspace_id = $1 and revoked_at is null
            order by created_at desc
            """,
            owner.workspace_id,
        )
        return [dict(row) for row in rows]

    @app.post("/v1/api-keys", status_code=201, tags=["Workspace"])
    async def create_api_key(
        body: ApiKeyCreate, owner: Owner, pool: Pool
    ) -> dict[str, Any]:
        """Create a key. It is shown once and cannot be recovered."""
        key, prefix, key_hash = new_api_key()
        async with pool.acquire() as connection, connection.transaction():
            await db.lock_workspace(connection, owner.workspace_id)
            active = await connection.fetchval(
                """
                select count(*) from aegis.api_keys
                where workspace_id = $1 and revoked_at is null
                """,
                owner.workspace_id,
            )
            if active >= MAX_API_KEYS:
                raise ApiError(
                    409, "too_many_keys", f"Revoke a key first; {MAX_API_KEYS} is the limit."
                )
            key_id = await connection.fetchval(
                """
                insert into aegis.api_keys (workspace_id, name, prefix, key_hash)
                values ($1, $2, $3, $4) returning id
                """,
                owner.workspace_id,
                body.name,
                prefix,
                key_hash,
            )
        return {"id": key_id, "name": body.name, "key": key}

    @app.delete("/v1/api-keys/{key_id}", status_code=204, tags=["Workspace"])
    async def revoke_api_key(key_id: uuid.UUID, owner: Owner, pool: Pool) -> None:
        revoked = await pool.fetchval(
            """
            update aegis.api_keys set revoked_at = now()
            where id = $1 and workspace_id = $2 and revoked_at is null
            returning id
            """,
            key_id,
            owner.workspace_id,
        )
        if revoked is None:
            raise ApiError(404, "not_found", "API key not found.")

    # --- Claims ------------------------------------------------------------

    @app.post("/v1/claims/verify", tags=["Claims"])
    async def verify_claims(
        body: ClaimRequest, caller: Caller, pool: Pool
    ) -> ClaimResponse:
        """Check a claim, or the claims in an AI answer, against live sources."""
        checker: ClaimChecker = app.state.claims
        checker.require_configured()
        if caller.user_id is None and not config.claims_via_api_key:
            raise ApiError(
                403,
                "forbidden",
                "Claims can only be checked by a signed-in person, not with an API key.",
            )
        text = body.text.strip()
        if body.mode == "claim" and len(text) > MAX_CLAIM_CHARS:
            raise ApiError(
                422,
                "invalid_input",
                f"A claim can have {MAX_CLAIM_CHARS} characters. "
                "Use mode 'answer' for longer text.",
            )

        reserved = 1 if body.mode == "claim" else body.max_claims
        await db.consume(
            pool, caller.workspace_id, "claims", reserved, config.daily_claims_cap
        )
        results: list[ClaimResult] = []
        failed: list[str] = []
        charged = 0
        try:
            claims = (
                [text]
                if body.mode == "claim"
                else await checker.extract(text, body.max_claims)
            )
            outcomes = await asyncio.gather(
                *(checker.verify(claim) for claim in claims), return_exceptions=True
            )
            for claim, outcome in zip(claims, outcomes, strict=True):
                if isinstance(outcome, ClaimResult):
                    results.append(outcome)
                elif isinstance(outcome, ProviderError):
                    logger.error("Claim check failed: %s", outcome)
                    failed.append(claim)
                else:
                    raise outcome
            # Finding no claims still used the provider, so it costs one.
            charged = len(results) if claims else 1
        except ProviderError as exc:
            logger.error("Claim extraction failed: %s", exc)
            raise ApiError(
                502, "provider_error", "The text could not be checked. Try again."
            ) from exc
        finally:
            await db.refund(pool, caller.workspace_id, "claims", reserved - charged)

        if failed and not results:
            raise ApiError(
                502, "provider_error", "The claim could not be checked. Try again."
            )
        if results and caller.user_id is not None:
            await pool.executemany(
                """
                insert into aegis.checks
                    (workspace_id, user_id, kind, outcome, subject, details)
                values ($1, $2, 'claim', $3, $4, $5)
                """,
                [
                    (
                        caller.workspace_id,
                        caller.user_id,
                        result.verdict,
                        result.claim,
                        result.model_dump(
                            mode="json",
                            # Google's terms do not allow storing suggestions.
                            exclude={"claim", "verdict", "search_suggestions_html"},
                        ),
                    )
                    for result in results
                ],
            )
        return ClaimResponse(claims=results, failed=failed)

    # --- Answers -----------------------------------------------------------

    @app.post("/v1/answers/check", tags=["Answers"])
    async def check_answers(
        body: AnswerCheck, caller: Caller, pool: Pool
    ) -> list[AnswerResult]:
        """Compare AI answers with their sources. Nothing is stored."""
        limit_items(body.items)
        await db.consume(pool, caller.workspace_id, "answers", len(body.items))
        results, _ = await asyncio.to_thread(
            validate_answers, {"strictness": body.strictness}, body.items
        )
        return results

    # --- Monitors ----------------------------------------------------------

    def limit_items(items: list[Any]) -> None:
        if len(items) > config.max_items_per_request:
            raise ApiError(
                413,
                "too_large",
                f"Send at most {config.max_items_per_request} items per request.",
            )
        if isinstance(items[0], AnswerItem) and text_length(items) > MAX_REQUEST_CHARS:
            raise ApiError(
                413, "too_large", f"Send at most {MAX_REQUEST_CHARS:,} characters per request."
            )

    @app.get("/v1/monitors", tags=["Monitors"])
    async def list_monitors(caller: Caller, pool: Pool) -> list[dict[str, Any]]:
        rows = await pool.fetch(
            """
            select m.id, m.kind, m.name, m.created_at,
                   coalesce(h.total, 0)::bigint as total_24h,
                   coalesce(h.flagged, 0)::bigint as flagged_24h
            from aegis.monitors m
            left join lateral (
                select sum(total) as total, sum(flagged) as flagged
                from aegis.monitor_hours
                where monitor_id = m.id and hour > now() - interval '24 hours'
            ) h on true
            where m.workspace_id = $1
              and not exists (select from aegis.models h where h.monitor_id = m.id)
            order by m.created_at desc
            """,
            caller.workspace_id,
        )
        return [dict(row) for row in rows]

    @app.post("/v1/monitors", status_code=201, tags=["Monitors"])
    async def create_monitor(
        body: MonitorCreate, caller: Caller, pool: Pool
    ) -> dict[str, Any]:
        """Create a monitor. Baseline rows are summarised, not stored."""
        if len(getattr(body, "baseline", None) or []) > 20 * config.max_items_per_request:
            raise ApiError(413, "too_large", "The baseline has too many rows.")
        if isinstance(body, AnswerMonitorCreate):
            compiled = {**body.model_dump(mode="json"), "profile": None}
        else:
            compiled = await asyncio.to_thread(compile_config, body)
        for key in ("kind", "name"):
            compiled.pop(key)
        monitor_id = await db.create_monitor(
            pool, caller.workspace_id, body.kind, body.name, compiled
        )
        return {"id": monitor_id, "kind": body.kind, "name": body.name}

    @app.get("/v1/monitors/{monitor_id}", tags=["Monitors"])
    async def monitor_status(
        monitor_id: uuid.UUID,
        caller: Caller,
        pool: Pool,
        hours: Annotated[int, Query(ge=1, le=720)] = 24,
    ) -> dict[str, Any]:
        """Volume, flagged items and drift over the last hours."""
        monitor = await db.get_monitor(pool, caller.workspace_id, monitor_id)
        history = await pool.fetch(
            """
            select hour, total, flagged from aegis.monitor_hours
            where monitor_id = $1 and hour > now() - make_interval(hours => $2)
            order by hour
            """,
            monitor_id,
            hours,
        )
        profile = monitor["config"]["profile"]
        health: dict[str, Any] = {"drift": None}
        if monitor["kind"] == "answers":
            health = await monitor_health(pool, monitor_id)
        elif profile is not None:
            counts = await db.live_counts(pool, monitor_id, hours)
            health["drift"] = drift_report(profile, counts)
        return {
            "id": monitor["id"],
            "kind": monitor["kind"],
            "name": monitor["name"],
            "created_at": monitor["created_at"],
            "hours": [dict(row) for row in history],
            **health,
        }

    @app.delete("/v1/monitors/{monitor_id}", status_code=204, tags=["Monitors"])
    async def delete_monitor(
        monitor_id: uuid.UUID, caller: Caller, pool: Pool
    ) -> None:
        deleted = await pool.fetchval(
            """
            delete from aegis.monitors m where id = $1 and workspace_id = $2
              and not exists (select from aegis.models h where h.monitor_id = m.id)
            returning id
            """,
            monitor_id,
            caller.workspace_id,
        )
        if deleted is None:
            raise ApiError(404, "not_found", "Monitor not found.")

    async def prepare_batch(
        pool: asyncpg.Pool,
        caller: Principal,
        monitor_id: uuid.UUID,
        kind: str,
        items: list[Any],
    ) -> asyncpg.Record:
        limit_items(items)
        monitor = await db.get_monitor(pool, caller.workspace_id, monitor_id)
        if monitor["kind"] != kind:
            raise ApiError(
                409, "wrong_kind", f"This monitor checks {monitor['kind']}."
            )
        await db.consume(pool, caller.workspace_id, kind, len(items))
        return monitor

    async def run_batch(
        pool: asyncpg.Pool, monitor: asyncpg.Record, validate: Any, items: list[Any]
    ) -> tuple[Any, Any]:
        try:
            return await asyncio.to_thread(validate, monitor["config"], items)
        except AegisError:
            await db.refund(
                pool, monitor["workspace_id"], monitor["kind"], len(items)
            )
            raise

    @app.post("/v1/monitors/{monitor_id}/predictions", tags=["Monitors"])
    async def check_predictions(
        monitor_id: uuid.UUID, body: PredictionBatch, caller: Caller, pool: Pool
    ) -> list[PredictionResult]:
        """Decide for each prediction whether to approve, review or reject it."""
        monitor = await prepare_batch(
            pool, caller, monitor_id, "predictions", body.items
        )
        results, bins = await run_batch(pool, monitor, validate_predictions, body.items)
        await db.save_monitor_results(
            pool,
            monitor,
            "prediction",
            len(results),
            bins,
            [
                (
                    r.decision,
                    r.id,
                    r.model_dump(mode="json", exclude={"id", "decision"}),
                    item.features,
                )
                for r, item in zip(results, body.items, strict=True)
                if r.decision != "approve"
            ],
        )
        return results

    @app.post("/v1/monitors/{monitor_id}/answers", tags=["Answers"])
    async def watch_answers(
        monitor_id: uuid.UUID, body: AnswerBatch, caller: Caller, pool: Pool
    ) -> list[AnswerResult]:
        """Check AI answers, keep the flagged ones for review, and watch for change."""
        monitor = await prepare_batch(pool, caller, monitor_id, "answers", body.items)
        results, bins = await run_batch(pool, monitor, validate_answers, body.items)
        await db.save_monitor_results(
            pool,
            monitor,
            "answer",
            len(results),
            bins,
            [
                flagged_answer(item, result)
                for item, result in zip(body.items, results, strict=True)
                if result.decision in ("review", "reject")
            ],
        )
        return results

    @app.post("/v1/monitors/{monitor_id}/records", tags=["Monitors"])
    async def check_records(
        monitor_id: uuid.UUID, body: RecordBatch, caller: Caller, pool: Pool
    ) -> list[RecordResult]:
        """Check records against the monitor's rules and baseline."""
        monitor = await prepare_batch(pool, caller, monitor_id, "records", body.items)
        results, bins = await run_batch(pool, monitor, validate_records, body.items)
        await db.save_monitor_results(
            pool,
            monitor,
            "record",
            len(results),
            bins,
            [
                (
                    r.status,
                    r.id,
                    r.model_dump(mode="json", include={"errors", "warnings"}),
                    item.data,
                )
                for r, item in zip(results, body.items, strict=True)
                if r.status != "valid"
            ],
        )
        return results

    @app.get("/v1/checks", tags=["Activity"])
    async def list_checks(
        caller: Caller,
        pool: Pool,
        before: int | None = None,
        open_only: bool = False,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> list[dict[str, Any]]:
        """Your own claims and all flagged items, newest first.

        Page with ``before=<id>``. ``open_only`` lists what still needs a decision.
        """
        rows = await pool.fetch(
            """
            select c.id, c.kind, c.outcome, c.subject, c.details, c.created_at,
                   c.item, c.finding, c.resolution, c.actual, c.resolved_at,
                   m.name as monitor, m.config -> 'classes' as classes
            from aegis.checks c left join aegis.monitors m on m.id = c.monitor_id
            where c.workspace_id = $1 and ($2::bigint is null or c.id < $2)
              and (c.kind <> 'claim' or c.user_id = $4)
              and (not $5 or (c.kind <> 'claim' and c.resolution is null))
            order by c.id desc limit $3
            """,
            caller.workspace_id,
            before,
            limit,
            caller.user_id,
            open_only,
        )
        return [dict(row) for row in rows]

    # --- Billing -----------------------------------------------------------

    @app.get("/v1/plans", tags=["Billing"])
    async def list_plans(pool: Pool) -> list[dict[str, Any]]:
        """Plans that can be used now: free, and paid ones that are set up."""
        rows = await pool.fetch(
            """
            select id, name, claims_quota, predictions_quota, records_quota,
                   investigations_quota, trainings_quota, answers_quota, max_models,
                   requests_per_minute, max_monitors, price_minor, currency
            from aegis.plans
            where id = 'free' or ($1 and razorpay_plan_id is not null)
            order by position
            """,
            config.billing_enabled,
        )
        return [dict(row) for row in rows]

    @app.post("/v1/billing/checkout", tags=["Billing"])
    async def checkout(body: CheckoutRequest, owner: Owner) -> dict[str, str]:
        url = await app.state.billing.checkout(owner.workspace_id, body.plan_id)
        return {"url": url}

    @app.post("/v1/billing/cancel", status_code=204, tags=["Billing"])
    async def cancel_subscription(owner: Owner) -> None:
        await app.state.billing.cancel(owner.workspace_id)

    @app.post("/webhooks/razorpay", include_in_schema=False)
    async def razorpay_webhook(
        request: Request,
        x_razorpay_signature: str | None = Header(default=None),
        x_razorpay_event_id: str | None = Header(default=None),
    ) -> dict[str, str]:
        await app.state.billing.handle_webhook(
            await request.body(), x_razorpay_signature, x_razorpay_event_id
        )
        return {"status": "ok"}

    add_solution_routes(
        app,
        config,
        Dependencies(current_principal, current_owner, get_pool),
    )

    # --- Dashboard ---------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
