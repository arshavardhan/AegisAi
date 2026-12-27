"""
Pydantic schemas for the AegisAI real-time REST API.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Payload for single-sample real-time reliability prediction."""

    sample: list[Any] | dict[str, Any] = Field(
        ...,
        description="Feature values for a single sample (as a list or feature dictionary).",
    )
    event_id: str | int | None = Field(
        default=None,
        description="Optional tracking identifier for this event.",
    )


class BatchPredictRequest(BaseModel):
    """Payload for batch real-time reliability prediction."""

    samples: list[list[Any] | dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of feature records.",
    )


class AuditRequest(BaseModel):
    """Payload for real-time dataset auditing."""

    samples: list[list[Any] | dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="Evaluation feature samples.",
    )
    labels: list[Any] | None = Field(
        default=None,
        description="Optional ground truth target labels for selective accuracy audit.",
    )


class ReliabilityResponse(BaseModel):
    """Reliability report response for a single event."""

    event_id: str | int
    prediction: Any
    confidence: float
    uncertainty: float
    ood: bool
    ood_score: float
    trust_score: float
    risk_level: str
    recommendation: str
    latency_ms: float
    timestamp_iso: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricsResponse(BaseModel):
    """Real-time streaming telemetry and rolling window metrics."""

    total_events: int
    window_size: int
    current_window_count: int
    rolling_trust_score: float
    rolling_confidence: float
    rolling_uncertainty: float
    rolling_ood_rate: float
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    current_tps: float


class HealthResponse(BaseModel):
    """Health and model metadata response."""

    status: str
    version: str
    framework: str
    is_fitted: bool
    is_calibrated: bool
    classes: list[Any]
