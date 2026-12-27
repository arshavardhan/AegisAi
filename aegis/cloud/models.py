"""Storage of trained models."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import hmac
import io
import json
import uuid
from collections import OrderedDict
from typing import Any

import asyncpg
import joblib

from aegis.cloud.errors import ApiError
from aegis.cloud.settings import CloudSettings
from aegis.cloud.training import HostedModel, TrainingOptions, train

_CACHE_SIZE = 32


def pack_rows(rows: list[dict[str, Any]]) -> bytes:
    return gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), 6)


def unpack_rows(data: bytes) -> list[dict[str, Any]]:
    return json.loads(gzip.decompress(data))


def sign(model_id: str, artifact: bytes, key: str) -> bytes:
    """Sign an artifact for one model, so it cannot stand in for another."""
    return hmac.new(
        key.encode(), model_id.encode() + b"\0" + artifact, hashlib.sha256
    ).digest()


def load_artifact(
    model_id: str, artifact: bytes, signature: bytes, key: str
) -> HostedModel:
    """Load a trained model after checking who made it."""
    if not hmac.compare_digest(sign(model_id, artifact, key), signature):
        raise ApiError(
            409,
            "model_untrusted",
            "This model was signed with a different key. Train it again.",
        )
    try:
        return joblib.load(io.BytesIO(artifact))
    except Exception as exc:
        raise ApiError(
            409, "model_outdated", "This model needs to be trained again."
        ) from exc


def train_job(
    model_id: str, dataset: bytes, options: dict[str, Any], key: str
) -> tuple[bytes, bytes, dict[str, Any], dict[str, Any]]:
    """Train in a separate process. Returns artifact, signature, config, report."""
    model, config, report = train(
        unpack_rows(dataset), TrainingOptions.model_validate(options)
    )
    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    artifact = buffer.getvalue()
    return artifact, sign(model_id, artifact, key), config, report


class ModelStore:
    """Loads trained models, keeping recent ones in memory."""

    def __init__(self, settings: CloudSettings, pool: asyncpg.Pool) -> None:
        self._key = settings.artifact_key
        self._pool = pool
        self._cache: OrderedDict[uuid.UUID, HostedModel] = OrderedDict()

    def require_configured(self) -> str:
        if self._key is None:
            raise ApiError(
                503, "not_configured", "Model training is not set up on this server."
            )
        return self._key.get_secret_value()

    async def get(self, model_id: uuid.UUID) -> HostedModel:
        """Return a ready model. A trained model never changes."""
        if model_id in self._cache:
            self._cache.move_to_end(model_id)
            return self._cache[model_id]
        key = self.require_configured()
        row = await self._pool.fetchrow(
            "select artifact, signature from aegis.models where id = $1 and status = 'ready'",
            model_id,
        )
        if row is None:
            raise ApiError(409, "not_ready", "The model is not ready yet.")
        model = await asyncio.to_thread(
            load_artifact, str(model_id), row["artifact"], row["signature"], key
        )
        self._cache[model_id] = model
        if len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return model
