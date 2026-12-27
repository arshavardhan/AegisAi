"""
FastAPI application for real-time model reliability evaluation.

Exposes REST endpoints for single and batch evaluation, rolling metrics,
dataset auditing and authenticated model reloading.
"""

from __future__ import annotations

import logging
import secrets
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from aegis.api.middleware import RequestGuardMiddleware
from aegis.api.schemas import (
    AuditRequest,
    BatchPredictRequest,
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    ReliabilityResponse,
)
from aegis.api.settings import ApiSettings
from aegis.core.exceptions import AegisError
from aegis.core.model import AegisModel
from aegis.monitoring.stream import RealtimeMonitor, StreamEvent
from aegis.version import __version__

logger = logging.getLogger("aegis.api")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def _to_serializable(val: Any) -> Any:
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, np.ndarray):
        val = val.tolist()
    if isinstance(val, dict):
        return {str(k): _to_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_serializable(v) for v in val]
    return val


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_400_BAD_REQUEST, detail=detail)


def _to_model_input(
    samples: list[list[Any] | dict[str, Any]],
    model: AegisModel,
) -> Any:
    """Convert request samples into a feature matrix in training order."""
    n_dicts = sum(isinstance(sample, dict) for sample in samples)

    if n_dicts == 0:
        if len({len(sample) for sample in samples}) != 1 or not samples[0]:
            raise _bad_request(
                "Every sample must have the same, non-zero number of features."
            )
        return samples

    if n_dicts != len(samples):
        raise _bad_request("Send samples either all as lists or all as objects.")

    names = model.feature_names
    if names is None:
        # Guessing by key order would silently swap features.
        raise _bad_request(
            "This model was fitted without feature names, so named features "
            "cannot be matched to columns. Send each sample as a list."
        )

    for index, sample in enumerate(samples):
        missing = [str(name) for name in names if str(name) not in sample]
        if missing:
            raise _bad_request(
                f"Sample {index} is missing features: {missing}."
            )
    return pd.DataFrame(
        [[sample[str(name)] for name in names] for sample in samples],
        columns=names,
    )


def _to_response(event: StreamEvent) -> ReliabilityResponse:
    return ReliabilityResponse(
        event_id=event.event_id,
        prediction=_to_serializable(event.prediction),
        confidence=event.confidence,
        uncertainty=event.uncertainty,
        ood=event.ood,
        ood_score=event.ood_score,
        trust_score=event.trust_score,
        risk_level=event.risk_level,
        recommendation=event.recommendation,
        latency_ms=event.latency_ms,
        timestamp_iso=event.timestamp_iso,
        metadata=_to_serializable(event.metadata),
    )


def _class_list(model: AegisModel) -> list[Any]:
    labels = model.wrapper.class_labels()
    return [] if labels is None else _to_serializable(labels)


def _load_startup_model(path: Path | None) -> AegisModel | None:
    """Load the configured artifact; on failure stay up but not ready."""
    if path is None:
        logger.warning("AEGIS_MODEL_PATH is not set; no model is loaded.")
        return None
    try:
        model = AegisModel.load(path)
    except (AegisError, OSError):
        logger.exception("Could not load the model from %s", path)
        return None
    logger.info("Loaded model from %s", path)
    return model


def _resolve_artifact(settings: ApiSettings, artifact: str | None) -> Path:
    """Return the artifact to reload, never outside the model directory."""
    if artifact is None:
        if settings.model_path is None:
            raise _bad_request("AEGIS_MODEL_PATH is not configured.")
        return settings.model_path

    if settings.model_dir is None:
        raise _bad_request(
            "Set AEGIS_MODEL_DIR to allow reloading a named artifact."
        )

    # Check the name for both path styles before touching the file system:
    # on Windows merely resolving "\\host\share" contacts that host.
    if (
        artifact in {"", ".", ".."}
        or "\0" in artifact
        or PurePosixPath(artifact).name != artifact
        or PureWindowsPath(artifact).name != artifact
    ):
        raise _bad_request("artifact must be a file name, not a path.")

    directory = settings.model_dir.resolve()
    target = (directory / artifact).resolve()
    if not target.is_relative_to(directory):  # e.g. a symbolic link
        raise _bad_request("artifact is outside the model directory.")
    return target


def create_app(
    model: AegisModel | None = None,
    window_size: int = 100,
    settings: ApiSettings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        model:
            Optional AegisModel to attach on startup. If omitted, the
            artifact configured in ``settings.model_path`` is loaded.
        window_size:
            Rolling metrics window size for the real-time monitor.
        settings:
            API settings. Read from the environment if omitted.

    Returns:
        Configured FastAPI application instance.
    """
    config = settings if settings is not None else ApiSettings.from_env()

    app = FastAPI(
        title="AegisAI Trust & Reliability Service",
        version=__version__,
        description=(
            "Prediction reliability layer. Evaluates prediction confidence, "
            "Shannon entropy, Z-score out-of-distribution risk and an "
            "aggregated trust score."
        ),
    )
    app.add_middleware(
        RequestGuardMiddleware, max_body_bytes=config.max_body_bytes
    )

    if config.api_key is None:
        logger.warning(
            "AEGIS_API_KEY is not set: the /v1 endpoints accept "
            "unauthenticated requests."
        )

    active_model = (
        model if model is not None else _load_startup_model(config.model_path)
    )
    app.state.model = active_model
    app.state.monitor = (
        RealtimeMonitor(active_model, window_size=window_size)
        if active_model is not None
        else None
    )

    def require_api_key(key: str | None = Security(_api_key_header)) -> None:
        if config.api_key is None:
            return
        if key is None or not secrets.compare_digest(
            key.encode("utf-8"), config.api_key.encode("utf-8")
        ):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid X-API-Key.",
            )

    def require_admin_key(
        key: str | None = Security(_admin_key_header),
    ) -> None:
        if config.admin_key is None:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                detail="Model reloading is disabled. Set AEGIS_ADMIN_KEY.",
            )
        if key is None or not secrets.compare_digest(
            key.encode("utf-8"), config.admin_key.encode("utf-8")
        ):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid X-Admin-Key.",
            )

    def get_monitor() -> RealtimeMonitor:
        # Handlers use this one object throughout, so a reload in the middle
        # of a request cannot mix two models.
        monitor = app.state.monitor
        if monitor is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No model is loaded.",
            )
        return monitor

    def check_batch_size(samples: list[Any]) -> None:
        if len(samples) > config.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Batch of {len(samples)} samples exceeds the limit of "
                    f"{config.max_batch_size}."
                ),
            )

    authenticated = [Depends(require_api_key)]

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        """Liveness: the process is running, with or without a model."""
        current_model = app.state.model
        if current_model is None:
            return HealthResponse(
                status="uninitialized",
                version=__version__,
                framework="none",
                is_fitted=False,
                is_calibrated=False,
                classes=[],
            )

        return HealthResponse(
            status="healthy",
            version=__version__,
            framework=current_model.wrapper.framework,
            is_fitted=current_model.is_fitted,
            is_calibrated=current_model.is_calibrated,
            classes=_class_list(current_model),
        )

    @app.get("/ready", tags=["Health"])
    def ready() -> dict[str, str]:
        """Readiness: 200 only when a fitted model can serve requests."""
        current_model = app.state.model
        if current_model is None or not current_model.is_fitted:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No fitted model is loaded.",
            )
        return {"status": "ready"}

    @app.post(
        "/v1/predict",
        response_model=ReliabilityResponse,
        tags=["Inference"],
        summary="Evaluate one sample",
        dependencies=authenticated,
    )
    def predict(
        req: PredictRequest,
        monitor: RealtimeMonitor = Depends(get_monitor),
    ) -> ReliabilityResponse:
        X = _to_model_input([req.sample], monitor.model)
        try:
            events = monitor.process_batch(
                X,
                event_ids=None if req.event_id is None else [req.event_id],
                input_data=[req.sample],
            )
        except AegisError as exc:
            raise _bad_request(f"Evaluation failed: {exc}") from exc
        return _to_response(events[0])

    @app.post(
        "/v1/predict/batch",
        response_model=list[ReliabilityResponse],
        tags=["Inference"],
        summary="Evaluate many samples with one model call",
        dependencies=authenticated,
    )
    def predict_batch(
        req: BatchPredictRequest,
        monitor: RealtimeMonitor = Depends(get_monitor),
    ) -> list[ReliabilityResponse]:
        check_batch_size(req.samples)
        X = _to_model_input(req.samples, monitor.model)
        try:
            events = monitor.process_batch(
                X,
                event_ids=[
                    f"batch_{idx}" for idx in range(1, len(req.samples) + 1)
                ],
                input_data=req.samples,
            )
        except AegisError as exc:
            raise _bad_request(f"Batch evaluation failed: {exc}") from exc
        return [_to_response(event) for event in events]

    @app.get(
        "/v1/metrics",
        response_model=MetricsResponse,
        tags=["Telemetry"],
        summary="Rolling trust, latency and throughput of this process",
        dependencies=authenticated,
    )
    def metrics(
        monitor: RealtimeMonitor = Depends(get_monitor),
    ) -> MetricsResponse:
        return MetricsResponse(**monitor.get_metrics())

    @app.post(
        "/v1/audit",
        tags=["Audit"],
        summary="Dataset reliability audit",
        dependencies=authenticated,
    )
    def audit(
        req: AuditRequest,
        monitor: RealtimeMonitor = Depends(get_monitor),
    ) -> dict[str, Any]:
        check_batch_size(req.samples)
        X = _to_model_input(req.samples, monitor.model)
        try:
            report = monitor.model.audit(X, y=req.labels)
        except AegisError as exc:
            raise _bad_request(f"Audit failed: {exc}") from exc
        return {
            "summary": report.summary(),
            "metrics": _to_serializable(report.to_dict()),
        }

    @app.post(
        "/v1/model/reload",
        tags=["Admin"],
        summary="Reload the model from the configured location",
        dependencies=[Depends(require_admin_key)],
    )
    def reload_model(artifact: str | None = None) -> dict[str, Any]:
        """Reload AEGIS_MODEL_PATH, or a file name inside AEGIS_MODEL_DIR."""
        if config.workers > 1:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                detail=(
                    "Reloading would update only one of several workers. "
                    "Restart the service instead."
                ),
            )

        target = _resolve_artifact(config, artifact)
        try:
            loaded = AegisModel.load(target)
        except FileNotFoundError as exc:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, detail="Artifact not found."
            ) from exc
        except (AegisError, OSError) as exc:
            logger.exception("Could not reload the model from %s", target)
            raise HTTPException(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    "The artifact could not be loaded; the previous model "
                    "is still active. See the service log."
                ),
            ) from exc

        app.state.monitor = RealtimeMonitor(loaded, window_size=window_size)
        app.state.model = loaded
        logger.info("Reloaded model from %s", target)
        return {
            "status": "reloaded",
            "artifact": target.name,
            "framework": loaded.wrapper.framework,
            "is_calibrated": loaded.is_calibrated,
            "classes": _class_list(loaded),
        }

    return app


# Default app instance for standard ASGI servers
app = create_app()


def set_active_model(model: AegisModel, window_size: int = 100) -> None:
    """Set or replace the model on the default app instance."""
    app.state.monitor = RealtimeMonitor(model, window_size=window_size)
    app.state.model = model
