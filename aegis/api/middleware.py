"""ASGI middleware for the AegisAI REST API."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any

logger = logging.getLogger("aegis.api")

_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class RequestGuardMiddleware:
    """Limit body size, tag each request with an ID, and log the outcome.

    The body is read (up to the limit) before the application runs, so
    chunked requests without a Content-Length are limited as well.
    """

    def __init__(self, app: Any, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        headers = dict(scope["headers"])
        supplied = headers.get(b"x-request-id", b"").decode("latin-1")
        request_id = (
            supplied
            if _SAFE_REQUEST_ID.fullmatch(supplied)
            else uuid.uuid4().hex
        )
        status = 500

        async def tagged_send(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (b"x-request-id", request_id.encode("ascii")),
                    ],
                }
            await send(message)

        try:
            body = await self._read_body(headers, receive)
            if body is None:
                await self._reply(
                    tagged_send,
                    413,
                    f"Request body exceeds {self.max_body_bytes} bytes.",
                )
                return

            delivered = False

            async def replay() -> Any:
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}

            try:
                await self.app(scope, replay, tagged_send)
            except Exception:
                # Details go to the log only; clients get the request ID.
                logger.exception("Unhandled error request_id=%s", request_id)
                if status != 500:
                    raise  # The response has already started.
                await self._reply(tagged_send, 500, "Internal server error.")
        finally:
            logger.info(
                "method=%s path=%r status=%d duration_ms=%.1f request_id=%s",
                scope["method"],
                scope["path"],
                status,
                (time.perf_counter() - started) * 1000.0,
                request_id,
            )

    async def _read_body(
        self, headers: dict[bytes, bytes], receive: Any
    ) -> bytes | None:
        """Return the request body, or None when it is too large."""
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_body_bytes:
            return None

        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_body_bytes:
                return None
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        return b"".join(chunks)

    @staticmethod
    async def _reply(send: Any, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
