"""
Reading and writing AegisModel artifacts.

Artifacts are joblib (pickle) files, which can execute code when loaded.
An optional HMAC-SHA256 signature stored in ``<artifact>.sig`` lets a
deployment refuse files that were not produced with its secret key.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib

from aegis.core.exceptions import ModelCompatibilityError

SIGNING_KEY_ENV = "AEGIS_ARTIFACT_KEY"


def _resolve_key(key: str | bytes | None) -> bytes | None:
    value = key if key is not None else os.getenv(SIGNING_KEY_ENV)
    if not value:
        return None
    return value.encode("utf-8") if isinstance(value, str) else value


def signature_path(path: Path) -> Path:
    """Return where the signature of an artifact is stored."""
    return path.with_name(path.name + ".sig")


def _replace_file(path: Path, data: bytes) -> None:
    """Write a file so that readers never see it half-written."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        # mkstemp creates 0600; the service may run as a different user.
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_artifact(
    bundle: dict[str, Any],
    path: Path,
    compress: int = 3,
    key: str | bytes | None = None,
) -> None:
    """Serialize a bundle to disk and sign it when a key is available."""
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer, compress=compress)
    data = buffer.getvalue()
    secret = _resolve_key(key)

    _replace_file(path, data)
    if secret is not None:
        digest = hmac.new(secret, data, hashlib.sha256).hexdigest()
        _replace_file(signature_path(path), digest.encode("ascii"))
    else:
        # A signature left over from an earlier save no longer matches.
        signature_path(path).unlink(missing_ok=True)


def read_artifact(path: Path, key: str | bytes | None = None) -> Any:
    """Load a bundle, checking its signature first when a key is available."""
    data = path.read_bytes()
    secret = _resolve_key(key)

    if secret is not None:
        try:
            stored = signature_path(path).read_bytes().strip()
        except FileNotFoundError as exc:
            raise ModelCompatibilityError(
                "Artifact is not signed, but a signing key is configured."
            ) from exc
        expected = hmac.new(secret, data, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(stored, expected.encode("ascii")):
            raise ModelCompatibilityError(
                "Artifact signature does not match. The file was altered or "
                "signed with a different key."
            )

    # Load the bytes that were verified, not whatever is on disk by now.
    return joblib.load(io.BytesIO(data))
