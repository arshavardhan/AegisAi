"""Environment configuration of the AegisAI REST API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}.")
    return value


@dataclass(frozen=True)
class ApiSettings:
    """Settings of one API instance. Secrets are kept out of ``repr``."""

    #: Required in ``X-API-Key`` for the /v1 endpoints. None leaves them open.
    api_key: str | None = field(default=None, repr=False)
    #: Required in ``X-Admin-Key`` to reload a model. None disables reloading.
    admin_key: str | None = field(default=None, repr=False)
    #: Artifact loaded at startup.
    model_path: Path | None = None
    #: Only directory from which a reload may pick another artifact.
    model_dir: Path | None = None
    max_batch_size: int = 1000
    max_body_bytes: int = 10 * 1024 * 1024
    workers: int = 1

    @classmethod
    def from_env(cls) -> "ApiSettings":
        """Read the settings from AEGIS_* environment variables."""
        model_path = os.getenv("AEGIS_MODEL_PATH")
        model_dir = os.getenv("AEGIS_MODEL_DIR")
        return cls(
            api_key=os.getenv("AEGIS_API_KEY") or None,
            admin_key=os.getenv("AEGIS_ADMIN_KEY") or None,
            model_path=Path(model_path) if model_path else None,
            model_dir=Path(model_dir) if model_dir else None,
            max_batch_size=_positive_int("AEGIS_MAX_BATCH_SIZE", 1000),
            max_body_bytes=_positive_int(
                "AEGIS_MAX_BODY_BYTES", 10 * 1024 * 1024
            ),
            workers=_positive_int("WORKERS", 1),
        )
