"""Paid plans through Razorpay Subscriptions."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import asyncpg
import httpx

from aegis.cloud.errors import ApiError
from aegis.cloud.settings import CloudSettings

logger = logging.getLogger("aegis.cloud.billing")

API = "https://api.razorpay.com/v1"
#: How long an unpaid checkout link stays valid.
CHECKOUT_SECONDS = 3600
#: Number of monthly charges a customer authorises (ten years).
BILLING_CYCLES = 120

#: "pending" means a charge failed and Razorpay is retrying it.
PAID_STATUSES = ("active", "pending")
CLOSED_STATUSES = ("cancelled", "completed", "expired")


def _timestamp(value: Any) -> datetime | None:
    return datetime.fromtimestamp(value, timezone.utc) if value else None


class Billing:
    """Checkout, cancellation and webhook handling."""

    def __init__(
        self, settings: CloudSettings, http: httpx.AsyncClient, pool: asyncpg.Pool
    ) -> None:
        self._settings = settings
        self._http = http
        self._pool = pool

    def require_enabled(self) -> None:
        if not self._settings.billing_enabled:
            raise ApiError(
                503, "not_configured", "Paid plans are not set up on this server."
            )

    async def _call(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            response = await self._http.request(
                method,
                API + path,
                json=body,
                auth=(
                    self._settings.razorpay_key_id,
                    self._settings.razorpay_key_secret.get_secret_value(),
                ),
                timeout=20,
            )
        except httpx.HTTPError as exc:
            logger.error("Razorpay %s %s failed: %r", method, path, exc)
            raise ApiError(
                502, "billing_unavailable", "The payment provider did not respond."
            ) from exc
        if response.is_error:
            logger.error(
                "Razorpay %s %s: HTTP %d %s",
                method, path, response.status_code, response.text[:500],
            )
            raise ApiError(
                502, "billing_error", "The payment provider rejected the request."
            )
        return response.json()

    async def fetch_plan(self, razorpay_plan_id: str) -> dict[str, Any]:
        return await self._call("GET", f"/plans/{razorpay_plan_id}")

    async def checkout(self, workspace_id: uuid.UUID, plan_id: str) -> str:
        """Start a subscription and return the page where it is paid."""
        self.require_enabled()
        plan = await self._pool.fetchrow(
            "select * from aegis.plans where id = $1 and razorpay_plan_id is not null",
            plan_id,
        )
        if plan is None:
            raise ApiError(404, "not_found", "This plan is not available.")

        current = await self._open_subscription(workspace_id)
        if current is not None:
            if current["status"] != "created":
                raise ApiError(
                    409,
                    "already_subscribed",
                    "Cancel the current subscription before choosing another plan.",
                )
            still_open = current["checkout_expires_at"] > datetime.now(timezone.utc)
            if still_open and current["plan_id"] == plan_id:
                return current["checkout_url"]
            await self._close_unpaid(current["id"])
            await self._pool.execute(
                """
                update aegis.subscriptions set status = 'expired'
                where id = $1 and status = 'created'
                """,
                current["id"],
            )

        expires = int(time.time()) + CHECKOUT_SECONDS
        created = await self._call(
            "POST",
            "/subscriptions",
            {
                "plan_id": plan["razorpay_plan_id"],
                "total_count": BILLING_CYCLES,
                "expire_by": expires,
                "notes": {"workspace_id": str(workspace_id)},
            },
        )
        try:
            await self._pool.execute(
                """
                insert into aegis.subscriptions
                    (id, workspace_id, plan_id, status, checkout_url, checkout_expires_at)
                values ($1, $2, $3, 'created', $4, $5)
                """,
                created["id"],
                workspace_id,
                plan_id,
                created["short_url"],
                _timestamp(expires),
            )
        except asyncpg.UniqueViolationError as exc:
            # Two checkouts at once: keep the first. The link of this one was
            # never shown to anyone and expires unpaid.
            raise ApiError(
                409, "checkout_in_progress", "A checkout is already open. Try again."
            ) from exc
        return created["short_url"]

    async def _close_unpaid(self, subscription_id: str) -> None:
        """Make sure an abandoned checkout can no longer be paid."""
        remote = await self._call("GET", f"/subscriptions/{subscription_id}")
        if remote["status"] in CLOSED_STATUSES:
            return
        if remote["status"] != "created":
            raise ApiError(
                409,
                "payment_in_progress",
                "Your last payment is still being processed. Check again shortly.",
            )
        await self._call(
            "POST",
            f"/subscriptions/{subscription_id}/cancel",
            {"cancel_at_cycle_end": False},
        )

    async def cancel(self, workspace_id: uuid.UUID) -> None:
        """Stop renewal. The plan stays until the paid period ends."""
        self.require_enabled()
        current = await self._open_subscription(workspace_id)
        if current is None or current["status"] == "created":
            raise ApiError(404, "not_found", "There is no subscription to cancel.")
        if current["cancel_at_cycle_end"]:
            return
        at_cycle_end = current["status"] == "active"
        await self._call(
            "POST",
            f"/subscriptions/{current['id']}/cancel",
            {"cancel_at_cycle_end": at_cycle_end},
        )
        await self._pool.execute(
            "update aegis.subscriptions set cancel_at_cycle_end = true where id = $1",
            current["id"],
        )

    async def _open_subscription(self, workspace_id: uuid.UUID) -> asyncpg.Record | None:
        return await self._pool.fetchrow(
            """
            select * from aegis.subscriptions
            where workspace_id = $1 and status <> all($2::text[])
            """,
            workspace_id,
            list(CLOSED_STATUSES),
        )

    async def handle_webhook(
        self, body: bytes, signature: str | None, event_id: str | None
    ) -> None:
        """Apply a Razorpay event. Safe to repeat and to receive out of order."""
        self.require_enabled()
        secret = self._settings.razorpay_webhook_secret.get_secret_value()
        expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        if not signature or not hmac.compare_digest(
            signature.encode("utf-8"), expected.encode("ascii")
        ):
            raise ApiError(400, "bad_signature", "The signature is not valid.")
        if not event_id:
            raise ApiError(400, "bad_event", "The event ID is missing.")

        event = json.loads(body)
        name = event["event"]
        if not name.startswith("subscription."):
            return
        entity = event["payload"]["subscription"]["entity"]
        happened_at = _timestamp(event["created_at"])

        async with self._pool.acquire() as connection, connection.transaction():
            is_new = await connection.fetchval(
                """
                insert into aegis.billing_events (id, event) values ($1, $2)
                on conflict do nothing returning true
                """,
                event_id,
                name,
            )
            if not is_new:
                return
            row = await connection.fetchrow(
                "select * from aegis.subscriptions where id = $1 for update",
                entity["id"],
            )
            if row is None:
                logger.warning("Event %s for unknown subscription", event_id)
                return
            if row["status"] in CLOSED_STATUSES or happened_at < row["last_event_at"]:
                return  # Late event; a newer state is already stored

            await connection.execute(
                """
                update aegis.subscriptions
                set status = $2, current_end = $3, last_event_at = $4
                where id = $1
                """,
                row["id"],
                entity["status"],
                _timestamp(entity.get("current_end")),
                happened_at,
            )
            if entity["status"] in PAID_STATUSES:
                plan_id = row["plan_id"]
            elif entity["status"] in ("created", "authenticated"):
                return  # Nothing has been charged yet
            else:
                plan_id = "free"
            await connection.execute(
                "update aegis.workspaces set plan_id = $2 where id = $1",
                row["workspace_id"],
                plan_id,
            )
            logger.info(
                "Subscription %s is %s; workspace %s is on %s",
                row["id"], entity["status"], row["workspace_id"], plan_id,
            )
