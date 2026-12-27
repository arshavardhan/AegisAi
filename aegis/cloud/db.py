"""Database access."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

import asyncpg

from aegis.cloud.errors import ApiError
from aegis.cloud.settings import CloudSettings


METRICS = ("claims", "predictions", "records", "investigations", "trainings", "answers")


async def _init_connection(connection: asyncpg.Connection) -> None:
    await connection.set_type_codec(
        "jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
    )


async def create_pool(settings: CloudSettings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        settings.database_url.get_secret_value(),
        min_size=1,
        max_size=settings.db_pool_size,
        # Supabase's transaction pooler (port 6543) hands each transaction to
        # any server connection, where cached statements would be missing.
        statement_cache_size=0,
        command_timeout=15,
        timeout=10,
        init=_init_connection,
    )


async def consume(
    pool: asyncpg.Pool,
    workspace_id: uuid.UUID,
    metric: str,
    amount: int,
    daily_cap: int | None = None,
) -> None:
    """Count a request and reserve quota, or raise the matching error."""
    row = await pool.fetchrow(
        "select * from aegis.consume($1, $2, $3, $4)",
        workspace_id,
        metric,
        amount,
        daily_cap,
    )
    outcome = row["outcome"]
    if outcome == "ok":
        return
    if outcome == "rate_limited":
        raise ApiError(
            429,
            "rate_limited",
            f"Your plan allows {row['quota']} requests per minute.",
            {"Retry-After": "60"},
        )
    if outcome == "quota_exceeded":
        raise ApiError(
            402,
            "quota_exceeded",
            f"This needs {amount} {metric}, but {row['used']} of {row['quota']} "
            "are used this month. Upgrade the plan or wait for next month.",
        )
    raise ApiError(
        503, "service_busy", "The service reached its daily limit. Try tomorrow."
    )


async def refund(
    pool: asyncpg.Pool, workspace_id: uuid.UUID, metric: str, amount: int
) -> None:
    if amount > 0:
        await pool.execute(
            "select aegis.refund($1, $2, $3)", workspace_id, metric, amount
        )


async def lock_workspace(
    connection: asyncpg.Connection, workspace_id: uuid.UUID
) -> int:
    """Serialize limit checks of one workspace; return its monitor limit."""
    return await connection.fetchval(
        """
        select p.max_monitors
        from aegis.workspaces w join aegis.plans p on p.id = w.plan_id
        where w.id = $1 for update of w
        """,
        workspace_id,
    )


async def create_monitor(
    pool: asyncpg.Pool,
    workspace_id: uuid.UUID,
    kind: str,
    name: str,
    config: dict[str, Any],
) -> uuid.UUID:
    """Store a monitor if the plan allows another one."""
    async with pool.acquire() as connection, connection.transaction():
        limit = await lock_workspace(connection, workspace_id)
        # Monitors of hosted models count towards the model limit instead.
        count = await connection.fetchval(
            """
            select count(*) from aegis.monitors m
            where workspace_id = $1
              and not exists (select from aegis.models h where h.monitor_id = m.id)
            """,
            workspace_id,
        )
        if count >= limit:
            raise ApiError(
                402, "monitor_limit", f"Your plan includes {limit} monitors."
            )
        return await connection.fetchval(
            """
            insert into aegis.monitors (workspace_id, kind, name, config)
            values ($1, $2, $3, $4) returning id
            """,
            workspace_id,
            kind,
            name,
            config,
        )


async def get_monitor(
    pool: asyncpg.Pool, workspace_id: uuid.UUID, monitor_id: uuid.UUID
) -> asyncpg.Record:
    row = await pool.fetchrow(
        "select * from aegis.monitors where id = $1 and workspace_id = $2",
        monitor_id,
        workspace_id,
    )
    if row is None:
        raise ApiError(404, "not_found", "Monitor not found.")
    return row


async def save_monitor_results(
    pool: asyncpg.Pool,
    monitor: asyncpg.Record,
    kind: str,
    total: int,
    bins: Sequence[Sequence[int]],
    flagged: Sequence[tuple[str, str, dict[str, Any], dict[str, Any]]],
) -> None:
    """Add one batch to the monitor's history.

    Only flagged items get a row of their own; everything else is counted.

    Args:
        flagged: (outcome, item ID, details, data) of each flagged item.
    """
    counts = Counter(
        (field, bin_) for row in bins for field, bin_ in enumerate(row)
    )
    # Same order in every transaction, so that concurrent batches queue for
    # row locks instead of deadlocking.
    cells = sorted(counts)

    async with pool.acquire() as connection, connection.transaction():
        await connection.execute(
            """
            insert into aegis.monitor_hours as h (monitor_id, hour, total, flagged)
            values ($1, date_trunc('hour', now()), $2, $3)
            on conflict (monitor_id, hour) do update
            set total = h.total + excluded.total, flagged = h.flagged + excluded.flagged
            """,
            monitor["id"],
            total,
            len(flagged),
        )
        if cells:
            await connection.execute(
                """
                insert into aegis.monitor_bins as b (monitor_id, hour, field, bin, n)
                select $1, date_trunc('hour', now()), t.field, t.bin, t.n
                from unnest($2::smallint[], $3::smallint[], $4::bigint[])
                    as t (field, bin, n)
                on conflict (monitor_id, hour, field, bin) do update
                set n = b.n + excluded.n
                """,
                monitor["id"],
                [field for field, _ in cells],
                [bin_ for _, bin_ in cells],
                [counts[cell] for cell in cells],
            )
        if flagged:
            await connection.execute(
                """
                update aegis.monitors
                set flagged_since_alert = flagged_since_alert + $2 where id = $1
                """,
                monitor["id"],
                len(flagged),
            )
            await connection.execute(
                """
                insert into aegis.checks
                    (workspace_id, monitor_id, kind, outcome, subject, details, item)
                select $1, $2, $3, t.outcome, t.subject, t.details, t.item
                from unnest($4::text[], $5::text[], $6::jsonb[], $7::jsonb[])
                    as t (outcome, subject, details, item)
                """,
                monitor["workspace_id"],
                monitor["id"],
                kind,
                *(list(column) for column in zip(*flagged, strict=True)),
            )


async def live_counts(
    pool: asyncpg.Pool | asyncpg.Connection, monitor_id: uuid.UUID, hours: int, until: int = 0
) -> dict[tuple[int, int], int]:
    """Count values per (field, bin) from ``hours`` ago to ``until`` hours ago."""
    rows = await pool.fetch(
        """
        select field, bin, sum(n)::bigint as n
        from aegis.monitor_bins
        where monitor_id = $1 and hour > now() - make_interval(hours => $2)
          and hour <= now() - make_interval(hours => $3)
        group by field, bin
        """,
        monitor_id,
        hours,
        until,
    )
    return {(row["field"], row["bin"]): row["n"] for row in rows}
