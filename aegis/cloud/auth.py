"""Authentication: Supabase sessions for people, API keys for programs."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any

import asyncpg
import httpx
import jwt

from aegis.cloud.errors import ApiError

KEY_PREFIX = "aeg_"


@dataclass(frozen=True)
class Principal:
    """Who is calling, and for which workspace."""

    workspace_id: uuid.UUID
    user_id: uuid.UUID | None = None
    role: str = "api_key"
    email: str | None = None


def unauthorized(message: str) -> ApiError:
    return ApiError(401, "unauthorized", message, {"WWW-Authenticate": "Bearer"})


def new_api_key() -> tuple[str, str, bytes]:
    """Return a new key, its displayable prefix, and the hash to store."""
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    return key, key[:12], hash_api_key(key)


def hash_api_key(key: str) -> bytes:
    # A fast hash is right here: the key has 256 random bits, so unlike a
    # password it cannot be guessed from its hash.
    return hashlib.sha256(key.encode("utf-8")).digest()


class SessionVerifier:
    """Verify Supabase access tokens with the project's public keys."""

    ALGORITHMS = ["ES256", "RS256"]
    _CACHE_SECONDS = 600
    _MIN_REFRESH_SECONDS = 30

    def __init__(self, auth_url: str, http: httpx.AsyncClient) -> None:
        self._auth_url = auth_url
        self._http = http
        self._keys: dict[str, Any] = {}
        self._fetched_at = float("-inf")
        self._lock = asyncio.Lock()

    async def _key(self, kid: str) -> Any:
        def stale() -> bool:
            age = time.monotonic() - self._fetched_at
            # An unknown key ID may be a new key, but is no reason to let
            # callers trigger a download with every request.
            limit = (
                self._CACHE_SECONDS
                if kid in self._keys
                else self._MIN_REFRESH_SECONDS
            )
            return age > limit

        if stale():
            async with self._lock:
                if stale():
                    await self._refresh()
        if kid not in self._keys:
            raise unauthorized("Your session is not valid. Sign in again.")
        return self._keys[kid]

    async def _refresh(self) -> None:
        try:
            response = await self._http.get(
                f"{self._auth_url}/.well-known/jwks.json", timeout=10
            )
            response.raise_for_status()
            key_set = jwt.PyJWKSet.from_dict(response.json())
        except (httpx.HTTPError, ValueError, jwt.PyJWTError) as exc:
            if self._keys:
                return  # Keep using the known keys during an outage
            raise ApiError(
                503, "auth_unavailable", "Sign-in is temporarily unavailable."
            ) from exc
        self._keys = {key.key_id: key.key for key in key_set.keys}
        self._fetched_at = time.monotonic()

    async def user(self, token: str) -> tuple[uuid.UUID, str | None]:
        """Return the user ID and email address of a valid token."""
        try:
            header = jwt.get_unverified_header(token)
            key = await self._key(str(header.get("kid")))
            claims = jwt.decode(
                token,
                key,
                algorithms=self.ALGORITHMS,
                audience="authenticated",
                issuer=self._auth_url,
                leeway=10,
                options={"require": ["exp", "sub", "aud", "iss"]},
            )
            user_id = uuid.UUID(claims["sub"])
        except (jwt.PyJWTError, ValueError) as exc:
            raise unauthorized("Your session is not valid. Sign in again.") from exc
        if claims.get("is_anonymous"):
            raise unauthorized("Anonymous sessions are not accepted.")
        return user_id, claims.get("email") or None


async def principal_from_api_key(pool: asyncpg.Pool, key: str) -> Principal:
    row = await pool.fetchrow(
        """
        select id, workspace_id,
               last_used_at is null or last_used_at < now() - interval '1 minute' as touch
        from aegis.api_keys
        where key_hash = $1 and revoked_at is null
        """,
        hash_api_key(key),
    )
    if row is None:
        raise unauthorized("The API key is not valid.")
    if row["touch"]:
        await pool.execute(
            "update aegis.api_keys set last_used_at = now() where id = $1", row["id"]
        )
    return Principal(workspace_id=row["workspace_id"])


async def principal_from_membership(
    pool: asyncpg.Pool,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    email: str | None = None,
) -> Principal:
    role = await pool.fetchval(
        "select role from aegis.members where workspace_id = $1 and user_id = $2",
        workspace_id,
        user_id,
    )
    if role is None:
        raise ApiError(404, "not_found", "Workspace not found.")
    return Principal(workspace_id=workspace_id, user_id=user_id, role=role, email=email)
