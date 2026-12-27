"""
Background jobs: training models, watching for drift, and sending alerts.

Runs inside the web process by default. For heavier use, set
AEGIS_EMBEDDED_WORKER=false and start any number of separate workers with
``python -m aegis.cloud.worker``.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import asyncpg
import httpx

from aegis.cloud import db
from aegis.cloud.answers import monitor_health
from aegis.cloud.alerts import DeliveryError, deliver
from aegis.cloud.models import train_job
from aegis.cloud.profiles import drift_report
from aegis.cloud.settings import CloudSettings
from aegis.core.exceptions import AegisError

logger = logging.getLogger("aegis.cloud.worker")

_IDLE_SECONDS = 2
_WATCH_SECONDS = 30
_TRAINING_TIMEOUT = 600
_MAX_ATTEMPTS = {"train": 2, "alert": 5}


class Worker:
    """Runs jobs from the database one after another."""

    def __init__(
        self, settings: CloudSettings, pool: asyncpg.Pool, http: httpx.AsyncClient
    ) -> None:
        self._settings = settings
        self._pool = pool
        self._http = http
        self._processes: ProcessPoolExecutor | None = None

    async def run(self) -> None:
        """Work until cancelled."""
        try:
            await asyncio.gather(self._loop(self.run_one, _IDLE_SECONDS), self._loop(self.watch, _WATCH_SECONDS))
        finally:
            self._stop_processes()

    async def _loop(self, action: Any, pause: float) -> None:
        while True:
            try:
                busy = await action()
            except Exception:
                logger.exception("Background work failed")
                busy = False
            if not busy:
                await asyncio.sleep(pause)

    async def run_one(self) -> bool:
        """Run the next job. Returns False when there is none."""
        job = await self._pool.fetchrow("select * from aegis.next_job()")
        if job is None:
            return False
        try:
            if job["kind"] == "train":
                await self._train(job)
            else:
                await deliver(
                    self._settings,
                    self._http,
                    job["payload"]["channel"],
                    job["payload"]["message"],
                )
        except Exception as exc:
            if not isinstance(exc, DeliveryError):
                logger.exception("Job %s failed", job["id"])
            if job["attempts"] < _MAX_ATTEMPTS[job["kind"]]:
                await self._pool.execute(
                    "update aegis.jobs set run_at = now() + make_interval(secs => $2) where id = $1",
                    job["id"],
                    float(30 * 4 ** (job["attempts"] - 1)),
                )
                return True
            logger.error("Job %s given up: %s", job["id"], exc)
            if job["kind"] == "train":
                await self._training_failed(
                    job, "Training failed because of a problem on our side."
                )
        await self._pool.execute("delete from aegis.jobs where id = $1", job["id"])
        return True

    # --- Training ----------------------------------------------------------

    def _stop_processes(self) -> None:
        if self._processes is None:
            return
        for process in list((self._processes._processes or {}).values()):
            process.kill()
        self._processes.shutdown(wait=False, cancel_futures=True)
        self._processes = None

    async def _train(self, job: asyncpg.Record) -> None:
        model_id = uuid.UUID(job["payload"]["model_id"])
        model = await self._pool.fetchrow(
            "select * from aegis.models where id = $1 and status = 'queued'", model_id
        )
        if model is None:
            return  # Deleted, or already done
        if self._settings.artifact_key is None:
            await self._training_failed(job, "Training is not set up on this server.")
            return

        # A process of its own keeps the service responsive, and can be
        # stopped when training takes too long.
        if self._processes is None:
            self._processes = ProcessPoolExecutor(
                1, mp_context=multiprocessing.get_context("spawn")
            )
        try:
            artifact, signature, config, report = await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(
                    self._processes,
                    train_job,
                    str(model_id),
                    model["dataset"],
                    model["options"],
                    self._settings.artifact_key.get_secret_value(),
                ),
                _TRAINING_TIMEOUT,
            )
        except AegisError as exc:
            await self._training_failed(job, str(exc))
            return
        except (asyncio.TimeoutError, BrokenProcessPool):
            self._stop_processes()
            raise

        async with self._pool.acquire() as connection, connection.transaction():
            monitor_id = await connection.fetchval(
                """
                insert into aegis.monitors (workspace_id, kind, name, config)
                select workspace_id, 'predictions', name, $2
                from aegis.models where id = $1 and status = 'queued'
                returning id
                """,
                model_id,
                config,
            )
            if monitor_id is None:
                return  # Deleted meanwhile
            await connection.execute(
                """
                update aegis.models
                set status = 'ready', monitor_id = $2, report = $3, artifact = $4,
                    signature = $5, trained_at = now()
                where id = $1
                """,
                model_id,
                monitor_id,
                report,
                artifact,
                signature,
            )

    async def _training_failed(self, job: asyncpg.Record, problem: str) -> None:
        failed = await self._pool.fetchval(
            """
            update aegis.models set status = 'failed', problem = $2
            where id = $1 and status = 'queued' returning id
            """,
            uuid.UUID(job["payload"]["model_id"]),
            problem,
        )
        if failed:
            await db.refund(self._pool, job["workspace_id"], "trainings", 1)

    # --- Watching ----------------------------------------------------------

    async def watch(self) -> bool:
        """Look for drift, and queue alerts that are due."""
        await self._check_drift()
        async with self._pool.acquire() as connection, connection.transaction():
            due = await connection.fetch(
                """
                select id, workspace_id, name, flagged_since_alert
                from aegis.monitors m
                where flagged_since_alert > 0
                  and coalesce(last_alert_at, '-infinity') < now() - interval '15 minutes'
                  and exists (select from aegis.alert_channels c where c.workspace_id = m.workspace_id)
                limit 100 for update of m skip locked
                """
            )
            for monitor in due:
                n = monitor["flagged_since_alert"]
                await self._queue_alert(
                    connection,
                    monitor,
                    f"{monitor['name']}: {n:,} flagged",
                    f"{n:,} new {'item needs' if n == 1 else 'items need'} a look in "
                    f"{monitor['name']}.",
                    {"event": "items_flagged", "flagged": n},
                )
                await connection.execute(
                    """
                    update aegis.monitors
                    set flagged_since_alert = flagged_since_alert - $2, last_alert_at = now()
                    where id = $1
                    """,
                    monitor["id"],
                    n,
                )
        return False

    async def _check_drift(self) -> None:
        while True:
            async with self._pool.acquire() as connection, connection.transaction():
                monitor = await connection.fetchrow(
                    """
                    select id, workspace_id, name, kind, drift_status, config -> 'profile' as profile
                    from aegis.monitors m
                    where (kind = 'answers' or jsonb_typeof(config -> 'profile') = 'object')
                      and coalesce(drift_checked_at, '-infinity') < now() - interval '15 minutes'
                      and exists (
                          select from aegis.monitor_hours h
                          where h.monitor_id = m.id and h.hour > now() - interval '24 hours'
                      )
                    order by drift_checked_at nulls first
                    limit 1 for update skip locked
                    """
                )
                if monitor is None:
                    return
                worse = False
                if monitor["kind"] == "answers":
                    health = await monitor_health(connection, monitor["id"])
                    report, worse = health["drift"], health["quality"]["worse"]
                else:
                    report = drift_report(
                        monitor["profile"],
                        await db.live_counts(connection, monitor["id"], 24),
                    )
                status = "worse" if worse else report["status"]
                await connection.execute(
                    "update aegis.monitors set drift_status = $2, drift_checked_at = now() where id = $1",
                    monitor["id"],
                    status,
                )
                if worse and monitor["drift_status"] != "worse":
                    quality = health["quality"]
                    now = quality["flagged"] / quality["total"]
                    before = quality["flagged_before"] / quality["total_before"]
                    await self._queue_alert(
                        connection,
                        monitor,
                        f"{monitor['name']}: the answers got worse",
                        f"{now:.0%} of the answers in the last day were flagged, "
                        f"compared with {before:.0%} before.",
                        {"event": "quality_dropped", "flagged_share": round(now, 4), "flagged_share_before": round(before, 4)},
                    )
                elif status == "drifted" and monitor["drift_status"] not in ("drifted", "worse"):
                    fields = [f["name"] for f in report["fields"] if f["drifted"]][:10]
                    await self._queue_alert(
                        connection,
                        monitor,
                        f"{monitor['name']}: the data has changed",
                        f"New data in {monitor['name']} no longer looks normal. "
                        f"Changed: {', '.join(fields)}.",
                        {"event": "drift_detected", "fields": fields},
                    )

    async def _queue_alert(
        self,
        connection: asyncpg.Connection,
        monitor: asyncpg.Record,
        title: str,
        text: str,
        extra: dict[str, Any],
    ) -> None:
        link = f"{self._settings.public_url.rstrip('/')}/#monitors/{monitor['id']}"
        message = {
            "title": title,
            "text": f"{text}\n{link}",
            "monitor_id": str(monitor["id"]),
            **extra,
        }
        channels = await connection.fetch(
            "select kind, target, secret from aegis.alert_channels where workspace_id = $1",
            monitor["workspace_id"],
        )
        for channel in channels:
            await connection.execute(
                "insert into aegis.jobs (workspace_id, kind, payload) values ($1, 'alert', $2)",
                monitor["workspace_id"],
                {"channel": dict(channel), "message": message},
            )


async def _main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    settings = CloudSettings()
    async with (
        httpx.AsyncClient() as http,
        await db.create_pool(settings) as pool,
    ):
        logger.info("Worker started")
        await Worker(settings, pool, http).run()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        pass
