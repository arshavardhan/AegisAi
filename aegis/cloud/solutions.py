"""Routes for hosted models, reviews, investigations, files and alerts."""

# No "from __future__ import annotations" here; see app.py.

import asyncio
import csv
import io
import logging
import secrets
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import asyncpg
from fastapi import Depends, FastAPI, Path, Response
from pydantic import BaseModel, ConfigDict, Field

from aegis.cloud import db
from aegis.cloud.agent import Investigator
from aegis.cloud.alerts import DeliveryError, check_webhook_url, deliver
from aegis.cloud.auth import Principal
from aegis.cloud.claims import ProviderError
from aegis.cloud.errors import ApiError
from aegis.cloud.filecheck import check_file, monitor_config
from aegis.cloud.models import ModelStore, pack_rows, unpack_rows
from aegis.cloud.monitors import PredictionItem, PredictionResult, validate_predictions
from aegis.cloud.samples import SAMPLES, sample
from aegis.cloud.settings import CloudSettings
from aegis.cloud.training import MAX_ROWS, MIN_ROWS, TrainingOptions
from aegis.core.exceptions import AegisError

logger = logging.getLogger("aegis.cloud")

MAX_CHANNELS = 5
Row = dict[str, Any]
Name = Annotated[str, Field(min_length=1, max_length=80)]


@dataclass(frozen=True)
class Dependencies:
    """Functions shared with the main application."""

    caller: Callable[..., Any]
    owner: Callable[..., Any]
    pool: Callable[..., Any]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelCreate(Strict):
    name: Name
    rows: list[Row] = Field(description="History with known outcomes")
    options: TrainingOptions


class ScoreItem(Strict):
    id: str | None = Field(default=None, max_length=200)
    data: Row


class ScoreRequest(Strict):
    items: list[ScoreItem] = Field(min_length=1)


class GoalChange(Strict):
    goal: float | None = Field(
        description="One of the goals in the report, or null: a person decides everything"
    )


class Resolution(Strict):
    resolution: Literal["problem", "fine"]
    actual: str | None = Field(
        default=None, max_length=200, description="What the true outcome was"
    )


class FileRequest(Strict):
    rows: list[Row] = Field(min_length=2)


class FileMonitorCreate(FileRequest):
    name: Name


class ChannelCreate(Strict):
    kind: Literal["webhook", "email"]
    url: str | None = Field(default=None, description="Only for webhooks")


_MODEL_COLUMNS = """
    id, name, status, problem, options, report, monitor_id, parent_id,
    n_reviewed, created_at, trained_at,
    (select config -> 'goal' from aegis.monitors where id = monitor_id) as goal
"""


def add_solution_routes(
    app: FastAPI, config: CloudSettings, dependencies: Dependencies
) -> None:
    """Add the routes to the application."""
    Caller = Annotated[Principal, Depends(dependencies.caller)]
    Owner = Annotated[Principal, Depends(dependencies.owner)]
    Pool = Annotated[asyncpg.Pool, Depends(dependencies.pool)]

    def require_person(caller: Principal) -> uuid.UUID:
        if caller.user_id is None:
            raise ApiError(403, "forbidden", "Only a signed-in person can do this.")
        return caller.user_id

    async def get_model(
        pool: asyncpg.Pool, caller: Principal, model_id: uuid.UUID
    ) -> asyncpg.Record:
        row = await pool.fetchrow(
            f"select {_MODEL_COLUMNS} from aegis.models where id = $1 and workspace_id = $2",
            model_id,
            caller.workspace_id,
        )
        if row is None:
            raise ApiError(404, "not_found", "Model not found.")
        return row

    # --- Models ------------------------------------------------------------

    @app.get("/v1/models", tags=["Models"])
    async def list_models(caller: Caller, pool: Pool) -> list[dict[str, Any]]:
        rows = await pool.fetch(
            f"""
            select {_MODEL_COLUMNS} from aegis.models
            where workspace_id = $1 order by created_at desc
            """,
            caller.workspace_id,
        )
        return [dict(row) for row in rows]

    async def queue_training(
        pool: asyncpg.Pool,
        caller: Principal,
        name: str,
        rows: list[Row],
        options: dict[str, Any],
        parent_id: uuid.UUID | None = None,
        n_reviewed: int = 0,
    ) -> dict[str, Any]:
        store: ModelStore = app.state.models
        store.require_configured()
        if not MIN_ROWS <= len(rows) <= MAX_ROWS:
            raise ApiError(
                422,
                "invalid_input",
                f"Send {MIN_ROWS} to {MAX_ROWS:,} rows of history. "
                f"There are {len(rows):,}.",
            )
        dataset = await asyncio.to_thread(pack_rows, rows)
        await db.consume(pool, caller.workspace_id, "trainings", 1)
        try:
            async with pool.acquire() as connection, connection.transaction():
                limit = await connection.fetchval(
                    """
                    select p.max_models
                    from aegis.workspaces w join aegis.plans p on p.id = w.plan_id
                    where w.id = $1 for update of w
                    """,
                    caller.workspace_id,
                )
                count = await connection.fetchval(
                    """
                    select count(*) from aegis.models
                    where workspace_id = $1 and status <> 'failed'
                    """,
                    caller.workspace_id,
                )
                if count >= limit:
                    raise ApiError(
                        402, "model_limit", f"Your plan includes {limit} models. Delete one first."
                    )
                model_id = await connection.fetchval(
                    """
                    insert into aegis.models
                        (workspace_id, name, options, dataset, parent_id, n_reviewed)
                    values ($1, $2, $3, $4, $5, $6) returning id
                    """,
                    caller.workspace_id,
                    name,
                    options,
                    dataset,
                    parent_id,
                    n_reviewed,
                )
                await connection.execute(
                    """
                    insert into aegis.jobs (workspace_id, kind, payload)
                    values ($1, 'train', $2)
                    """,
                    caller.workspace_id,
                    {"model_id": str(model_id)},
                )
        except Exception:
            await db.refund(pool, caller.workspace_id, "trainings", 1)
            raise
        return {"id": model_id, "name": name, "status": "queued"}

    @app.post("/v1/models", status_code=202, tags=["Models"])
    async def create_model(
        body: ModelCreate, caller: Caller, pool: Pool
    ) -> dict[str, Any]:
        """Train a model on your history. Ask for its status until it is ready."""
        return await queue_training(
            pool, caller, body.name, body.rows, body.options.model_dump(mode="json")
        )

    @app.get("/v1/models/{model_id}", tags=["Models"])
    async def model_status(
        model_id: uuid.UUID, caller: Caller, pool: Pool
    ) -> dict[str, Any]:
        row = dict(await get_model(pool, caller, model_id))
        row["new_reviews"] = await pool.fetchval(
            """
            select count(*) from aegis.checks
            where monitor_id = $1 and actual is not null and item is not null
            """,
            row["monitor_id"],
        )
        return row

    @app.patch("/v1/models/{model_id}", status_code=204, tags=["Models"])
    async def change_goal(
        model_id: uuid.UUID, body: GoalChange, owner: Owner, pool: Pool
    ) -> None:
        """Change how accurate automatic decisions must be."""
        row = await get_model(pool, owner, model_id)
        if row["monitor_id"] is None:
            raise ApiError(409, "not_ready", "The model is not ready yet.")
        levels = {level["goal"]: level["cutoffs"] for level in row["report"]["levels"]}
        if body.goal is None:
            cutoffs = dict.fromkeys(row["report"]["outcomes"])
        elif body.goal in levels:
            cutoffs = levels[body.goal]
        else:
            raise ApiError(
                422, "invalid_input", f"The goal must be one of {sorted(levels)}, or null."
            )
        await pool.execute(
            "update aegis.monitors set config = config || $2 where id = $1",
            row["monitor_id"],
            {"goal": body.goal, "cutoffs": cutoffs},
        )

    @app.delete("/v1/models/{model_id}", status_code=204, tags=["Models"])
    async def delete_model(model_id: uuid.UUID, owner: Owner, pool: Pool) -> None:
        """Delete a model with its training data, history and reviews."""
        row = await get_model(pool, owner, model_id)
        async with pool.acquire() as connection, connection.transaction():
            await connection.execute("delete from aegis.models where id = $1", model_id)
            await connection.execute(
                "delete from aegis.monitors where id = $1", row["monitor_id"]
            )

    @app.post("/v1/models/{model_id}/retrain", status_code=202, tags=["Models"])
    async def retrain_model(
        model_id: uuid.UUID, owner: Owner, pool: Pool
    ) -> dict[str, Any]:
        """Train a new version that also learns from your reviews.

        The current model keeps working. Compare both, then switch.
        """
        row = await get_model(pool, owner, model_id)
        target = row["options"]["target"]
        reviewed = await pool.fetch(
            """
            select item, actual from aegis.checks
            where monitor_id = $1 and actual is not null and item is not null
            order by id
            """,
            row["monitor_id"],
        )
        if not reviewed:
            raise ApiError(
                409, "nothing_new", "Review some cases and enter their true outcome first."
            )
        dataset = await pool.fetchval(
            "select dataset from aegis.models where id = $1", model_id
        )
        rows = await asyncio.to_thread(unpack_rows, dataset)
        rows += [{**item["item"], target: item["actual"]} for item in reviewed]
        return await queue_training(
            pool,
            owner,
            row["name"],
            rows,
            row["options"],
            model_id,
            row["n_reviewed"] + len(reviewed),
        )

    @app.post("/v1/models/{model_id}/score", tags=["Models"])
    async def score(
        model_id: uuid.UUID, body: ScoreRequest, caller: Caller, pool: Pool
    ) -> list[PredictionResult]:
        """Predict outcomes, and say which predictions can be acted on."""
        if len(body.items) > config.max_items_per_request:
            raise ApiError(
                413,
                "too_large",
                f"Send at most {config.max_items_per_request} items per request.",
            )
        row = await get_model(pool, caller, model_id)
        store: ModelStore = app.state.models
        model = await store.get(model_id)
        monitor = await db.get_monitor(pool, caller.workspace_id, row["monitor_id"])
        await db.consume(pool, caller.workspace_id, "predictions", len(body.items))

        # Never let an outcome that is already filled in reach the reviewer.
        target = row["options"]["target"]
        rows = [{k: v for k, v in i.data.items() if k != target} for i in body.items]

        def run() -> tuple[list[PredictionResult], list[list[int]]]:
            items = [
                PredictionItem(id=item.id, features=data, probabilities=p.tolist())
                for item, data, p in zip(
                    body.items, rows, model.probabilities(rows), strict=True
                )
            ]
            return validate_predictions(monitor["config"], items)

        try:
            results, bins = await asyncio.to_thread(run)
        except AegisError:
            await db.refund(pool, caller.workspace_id, "predictions", len(body.items))
            raise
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
                    data,
                )
                for r, data in zip(results, rows, strict=True)
                if r.decision != "approve"
            ],
        )
        return results

    # --- Review ------------------------------------------------------------

    CheckId = Annotated[int, Path(ge=1, le=2**63 - 1)]

    async def get_case(
        pool: asyncpg.Pool, caller: Principal, check_id: int
    ) -> asyncpg.Record:
        row = await pool.fetchrow(
            """
            select c.*, m.name as monitor, m.config,
                   h.id as model_id, h.options as model_options
            from aegis.checks c
            join aegis.monitors m on m.id = c.monitor_id
            left join aegis.models h on h.monitor_id = m.id
            where c.id = $1 and c.workspace_id = $2 and c.item is not null
            """,
            check_id,
            caller.workspace_id,
        )
        if row is None:
            raise ApiError(404, "not_found", "Case not found.")
        return row

    @app.post("/v1/checks/{check_id}/resolve", status_code=204, tags=["Review"])
    async def resolve(
        check_id: CheckId, body: Resolution, caller: Caller, pool: Pool
    ) -> None:
        """Record a person's decision. It can be corrected later."""
        user_id = require_person(caller)
        case = await get_case(pool, caller, check_id)
        actual = body.actual
        if actual is not None:
            classes = case["config"].get("classes")
            if case["kind"] != "prediction" or actual not in map(str, classes):
                raise ApiError(422, "invalid_input", "This is not a possible outcome.")
        await pool.execute(
            """
            update aegis.checks
            set resolution = $2, actual = $3, resolved_by = $4, resolved_at = now()
            where id = $1
            """,
            check_id,
            body.resolution,
            actual,
            user_id,
        )

    @app.post("/v1/checks/{check_id}/investigate", tags=["Review"])
    async def investigate(
        check_id: CheckId, caller: Caller, pool: Pool
    ) -> dict[str, Any]:
        """Let the agent gather facts about a flagged item. It never decides."""
        require_person(caller)
        agent: Investigator = app.state.agent
        if not agent.gemini.configured:
            raise ApiError(
                503, "not_configured", "The agent is not set up on this server."
            )
        case = await get_case(pool, caller, check_id)
        await db.consume(
            pool, caller.workspace_id, "investigations", 1, config.daily_investigations_cap
        )
        try:
            finding = await agent.investigate(case, app.state.models)
        except (ProviderError, ApiError) as exc:
            await db.refund(pool, caller.workspace_id, "investigations", 1)
            if isinstance(exc, ApiError):
                raise
            logger.error("Investigation failed: %s", exc)
            raise ApiError(
                502, "provider_error", "The agent could not finish. Try again."
            ) from exc
        await pool.execute(
            "update aegis.checks set finding = $2 where id = $1", check_id, finding
        )
        return finding

    # --- Files -------------------------------------------------------------

    async def consume_file(
        pool: asyncpg.Pool, caller: Principal, rows: list[Row]
    ) -> None:
        if len(rows) > 20 * config.max_items_per_request:
            raise ApiError(413, "too_large", "The file has too many rows.")
        await db.consume(pool, caller.workspace_id, "records", len(rows))

    @app.post("/v1/files/check", tags=["Files"])
    async def check_data_file(
        body: FileRequest, caller: Caller, pool: Pool
    ) -> dict[str, Any]:
        """Find likely mistakes. The file is not stored."""
        await consume_file(pool, caller, body.rows)
        try:
            result = await asyncio.to_thread(check_file, body.rows)
        except AegisError:
            await db.refund(pool, caller.workspace_id, "records", len(body.rows))
            raise
        result.pop("_bad_rows")
        return result

    @app.post("/v1/files/monitor", status_code=201, tags=["Files"])
    async def monitor_from_file(
        body: FileMonitorCreate, caller: Caller, pool: Pool
    ) -> dict[str, Any]:
        """Create a records monitor whose rules come from the file's good rows."""
        if len(body.rows) > 20 * config.max_items_per_request:
            raise ApiError(413, "too_large", "The file has too many rows.")
        compiled = await asyncio.to_thread(monitor_config, body.rows)
        monitor_id = await db.create_monitor(
            pool, caller.workspace_id, "records", body.name, compiled
        )
        return {"id": monitor_id, "kind": "records", "name": body.name}

    @app.get("/v1/samples/{name}", tags=["Files"])
    async def sample_file(name: str) -> Response:
        """Synthetic sample data as CSV: lending, fraud, churn, orders or answers."""
        if name not in SAMPLES:
            raise ApiError(404, "not_found", "Sample not found.")
        rows = await asyncio.to_thread(sample, name)
        text = io.StringIO()
        writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return Response(
            text.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}-sample.csv"'},
        )

    # --- Alerts ------------------------------------------------------------

    @app.get("/v1/alert-channels", tags=["Alerts"])
    async def list_channels(owner: Owner, pool: Pool) -> list[dict[str, Any]]:
        rows = await pool.fetch(
            """
            select id, kind, target, created_at from aegis.alert_channels
            where workspace_id = $1 order by created_at
            """,
            owner.workspace_id,
        )
        return [dict(row) for row in rows]

    @app.post("/v1/alert-channels", status_code=201, tags=["Alerts"])
    async def create_channel(
        body: ChannelCreate, owner: Owner, pool: Pool
    ) -> dict[str, Any]:
        """Add a webhook, or your own email address."""
        if body.kind == "webhook":
            check_webhook_url(body.url or "")
            target = body.url
        else:
            if not config.email_enabled:
                raise ApiError(503, "not_configured", "Email is not set up on this server.")
            # Only the verified sign-in address, so that alerts cannot be
            # used to send mail to strangers.
            if owner.email is None:
                raise ApiError(409, "no_email", "Your account has no email address.")
            target = owner.email
        secret = secrets.token_urlsafe(32)
        try:
            async with pool.acquire() as connection, connection.transaction():
                await connection.execute(
                    "select 1 from aegis.workspaces where id = $1 for update",
                    owner.workspace_id,
                )
                count = await connection.fetchval(
                    "select count(*) from aegis.alert_channels where workspace_id = $1",
                    owner.workspace_id,
                )
                if count >= MAX_CHANNELS:
                    raise ApiError(409, "too_many", f"{MAX_CHANNELS} is the limit.")
                channel_id = await connection.fetchval(
                    """
                    insert into aegis.alert_channels (workspace_id, kind, target, secret)
                    values ($1, $2, $3, $4) returning id
                    """,
                    owner.workspace_id,
                    body.kind,
                    target,
                    secret,
                )
        except asyncpg.UniqueViolationError as exc:
            raise ApiError(409, "exists", "Alerts already go there.") from exc
        return {
            "id": channel_id,
            "kind": body.kind,
            "target": target,
            "secret": secret if body.kind == "webhook" else None,
        }

    @app.post("/v1/alert-channels/{channel_id}/test", status_code=204, tags=["Alerts"])
    async def test_channel(channel_id: uuid.UUID, owner: Owner, pool: Pool) -> None:
        channel = await pool.fetchrow(
            """
            select kind, target, secret from aegis.alert_channels
            where id = $1 and workspace_id = $2
            """,
            channel_id,
            owner.workspace_id,
        )
        if channel is None:
            raise ApiError(404, "not_found", "Alert not found.")
        message = {
            "event": "test",
            "title": "AegisAI test alert",
            "text": "Alerts from AegisAI will arrive here.",
        }
        try:
            await deliver(config, app.state.http, dict(channel), message)
        except DeliveryError as exc:
            logger.warning("Test alert failed: %s", exc)
            raise ApiError(502, "not_delivered", "The test alert did not arrive.") from exc

    @app.delete("/v1/alert-channels/{channel_id}", status_code=204, tags=["Alerts"])
    async def delete_channel(channel_id: uuid.UUID, owner: Owner, pool: Pool) -> None:
        deleted = await pool.fetchval(
            """
            delete from aegis.alert_channels where id = $1 and workspace_id = $2
            returning id
            """,
            channel_id,
            owner.workspace_id,
        )
        if deleted is None:
            raise ApiError(404, "not_found", "Alert not found.")
