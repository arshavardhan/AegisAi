"""
Real-time streaming reliability monitor and telemetry engine.

Provides RealtimeMonitor for evaluating streaming events with sub-millisecond
latency tracking, rolling window metrics, and real-time anomaly alerts.
"""

from __future__ import annotations

import collections
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from aegis.core.exceptions import ValidationError
from aegis.core.model import AegisModel
from aegis.core.report import PredictionReport


logger = logging.getLogger(__name__)


@dataclass
class StreamEvent:
    """Represents a single evaluated event in a real-time data stream."""

    event_id: str | int
    timestamp: float
    timestamp_iso: str
    latency_ms: float
    prediction: Any
    confidence: float
    uncertainty: float
    ood: bool
    ood_score: float
    trust_score: float
    risk_level: str
    recommendation: str
    input_data: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize event to a dictionary."""
        return asdict(self)

    def summary(self) -> str:
        """Return a compact single-line summary of the streaming event."""
        return (
            f"Event #{self.event_id} | "
            f"Latency: {self.latency_ms:.2f}ms | "
            f"Trust: {self.trust_score:.4f} | "
            f"Risk: {self.risk_level} | "
            f"Recommendation: {self.recommendation}"
        )


class RealtimeMonitor:
    """Real-time streaming reliability monitor for AegisAI models.

    Evaluates live incoming samples event-by-event with high-resolution
    latency tracking, rolling window reliability metrics, and anomaly
    alert callbacks.

    Attributes:
        model:
            The underlying fitted AegisModel.
        window_size:
            Number of recent events retained for rolling window statistics.
    """

    def __init__(
        self,
        model: AegisModel,
        window_size: int = 100,
        on_alert: Callable[[StreamEvent], None] | None = None,
        on_event: Callable[[StreamEvent], None] | None = None,
    ) -> None:
        """Initialize the real-time monitor.

        Args:
            model:
                Fitted AegisModel instance.
            window_size:
                Number of events in the rolling statistics window (default: 100).
            on_alert:
                Optional callback invoked when an event triggers HIGH risk or OOD anomaly.
            on_event:
                Optional callback invoked for every evaluated event.
        """
        self.model = model
        self.window_size = max(1, int(window_size))
        self.on_alert = on_alert
        self.on_event = on_event

        # The REST API evaluates requests from several threads at once.
        self._lock = threading.Lock()
        self._event_counter: int = 0
        self._trust_scores: collections.deque[float] = collections.deque(maxlen=self.window_size)
        self._uncertainties: collections.deque[float] = collections.deque(maxlen=self.window_size)
        self._confidences: collections.deque[float] = collections.deque(maxlen=self.window_size)
        self._ood_flags: collections.deque[int] = collections.deque(maxlen=self.window_size)
        self._latencies: collections.deque[float] = collections.deque(maxlen=self.window_size)
        self._event_timestamps: collections.deque[float] = collections.deque(maxlen=self.window_size)

    @property
    def total_events(self) -> int:
        """Total number of events processed since initialization."""
        return self._event_counter

    def process_sample(
        self,
        sample: Any,
        event_id: str | int | None = None,
        input_data: Any | None = None,
    ) -> StreamEvent:
        """Process a single incoming sample in real time.

        Args:
            sample:
                Feature sample to evaluate (1D array, list, DataFrame row, etc.).
            event_id:
                Optional custom event identifier. If None, auto-increments.
            input_data:
                Optional raw input payload to attach to the StreamEvent for context.

        Returns:
            StreamEvent containing the prediction, reliability report, and latency.
        """
        # Format input for predict() if passed as a single 1D array or Series
        if isinstance(sample, pd.Series):
            X_eval = sample.to_frame().T.infer_objects()
        elif isinstance(sample, (list, tuple)):
            if len(sample) > 0 and not isinstance(sample[0], (list, tuple, np.ndarray, dict, pd.Series)):
                X_eval = [sample]
            else:
                X_eval = sample
        elif isinstance(sample, np.ndarray) and sample.ndim == 1:
            X_eval = sample.reshape(1, -1)
        else:
            X_eval = sample

        # Measure evaluation latency with microsecond resolution
        t_start = time.perf_counter()
        report: PredictionReport = self.model.predict(X_eval)
        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        return self._record(
            report,
            latency_ms=latency_ms,
            event_id=event_id,
            input_data=input_data if input_data is not None else sample,
        )

    def process_batch(
        self,
        samples: Any,
        event_ids: Sequence[str | int] | None = None,
        input_data: Sequence[Any] | None = None,
    ) -> list[StreamEvent]:
        """Evaluate many samples with a single model call.

        Args:
            samples:
                Feature matrix with one row per sample.
            event_ids:
                Optional identifiers, one per sample.
            input_data:
                Optional raw payloads, one per sample.

        Returns:
            One StreamEvent per sample. ``latency_ms`` is the batch time
            divided by the number of samples.
        """
        t_start = time.perf_counter()
        reports = self.model.predict_batch(samples)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        for name, values in (("event_ids", event_ids), ("input_data", input_data)):
            if values is not None and len(values) != len(reports):
                raise ValidationError(
                    f"{name} must contain one entry per sample."
                )

        return [
            self._record(
                report,
                latency_ms=elapsed_ms / len(reports),
                event_id=event_ids[i] if event_ids is not None else None,
                input_data=input_data[i] if input_data is not None else None,
            )
            for i, report in enumerate(reports)
        ]

    def _record(
        self,
        report: PredictionReport,
        latency_ms: float,
        event_id: str | int | None,
        input_data: Any | None,
    ) -> StreamEvent:
        """Update the rolling window, build the event and run callbacks."""
        now = datetime.now(timezone.utc)

        with self._lock:
            self._event_counter += 1
            current_id = event_id if event_id is not None else self._event_counter
            self._trust_scores.append(float(report.trust_score))
            self._uncertainties.append(float(report.uncertainty))
            self._confidences.append(float(report.confidence))
            self._ood_flags.append(1 if report.ood else 0)
            self._latencies.append(latency_ms)
            self._event_timestamps.append(now.timestamp())

        event = StreamEvent(
            event_id=current_id,
            timestamp=now.timestamp(),
            timestamp_iso=now.isoformat(),
            latency_ms=round(latency_ms, 3),
            prediction=report.prediction,
            confidence=report.confidence,
            uncertainty=report.uncertainty,
            ood=report.ood,
            ood_score=report.ood_score,
            trust_score=report.trust_score,
            risk_level=report.risk_level.value,
            recommendation=report.recommendation.value,
            input_data=input_data,
            metadata=report.metadata,
        )

        if event.risk_level == "HIGH" or event.ood:
            self._notify(self.on_alert, event)
        self._notify(self.on_event, event)

        return event

    @staticmethod
    def _notify(
        callback: Callable[[StreamEvent], None] | None,
        event: StreamEvent,
    ) -> None:
        """Run a user callback; a failing one must not fail the prediction."""
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            logger.exception(
                "Monitor callback failed for event %s", event.event_id
            )

    def stream(
        self,
        data_source: Iterable[Any],
        delay: float = 0.0,
        print_live: bool = False,
        event_id_prefix: str = "evt_",
    ) -> Iterator[StreamEvent]:
        """Stream events from an iterable, generator, or DataFrame.

        Args:
            data_source:
                Sequence or generator of samples (DataFrame, list of dicts, etc.).
            delay:
                Optional sleep delay in seconds between events (e.g. 0.05).
            print_live:
                If True, prints a real-time colorized summary line to stdout.
            event_id_prefix:
                Prefix for generated event IDs.

        Yields:
            StreamEvent for each processed sample.
        """
        # Handle DataFrame by rows
        if isinstance(data_source, pd.DataFrame):
            for idx, (_, row) in enumerate(data_source.iterrows(), start=1):
                eid = f"{event_id_prefix}{idx}"
                event = self.process_sample(row, event_id=eid, input_data=row.to_dict())
                if print_live:
                    print(self.format_live_entry(event))
                if delay > 0:
                    time.sleep(delay)
                yield event
            return

        # Handle general iterable
        for idx, item in enumerate(data_source, start=1):
            eid = f"{event_id_prefix}{idx}"
            event = self.process_sample(item, event_id=eid, input_data=item)
            if print_live:
                print(self.format_live_entry(event))
            if delay > 0:
                time.sleep(delay)
            yield event

    def get_metrics(self) -> dict[str, Any]:
        """Compute rolling telemetry metrics over the current window.

        Returns:
            Dictionary containing rolling trust, uncertainty, confidence,
            OOD rate, latency statistics, and current throughput (TPS).
        """
        with self._lock:
            total = self._event_counter
            trust = list(self._trust_scores)
            confidences = list(self._confidences)
            uncertainties = list(self._uncertainties)
            ood_flags = list(self._ood_flags)
            latencies = list(self._latencies)
            timestamps = list(self._event_timestamps)

        n = len(trust)
        if n == 0:
            return {
                "total_events": total,
                "window_size": self.window_size,
                "current_window_count": 0,
                "rolling_trust_score": 0.0,
                "rolling_confidence": 0.0,
                "rolling_uncertainty": 0.0,
                "rolling_ood_rate": 0.0,
                "avg_latency_ms": 0.0,
                "min_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "current_tps": 0.0,
            }

        # Compute throughput over window
        t_span = max(timestamps) - min(timestamps) if n > 1 else 0.0
        tps = ((n - 1) / t_span) if t_span > 0.001 else 0.0

        return {
            "total_events": total,
            "window_size": self.window_size,
            "current_window_count": n,
            "rolling_trust_score": round(float(np.mean(trust)), 4),
            "rolling_confidence": round(float(np.mean(confidences)), 4),
            "rolling_uncertainty": round(float(np.mean(uncertainties)), 4),
            "rolling_ood_rate": round(float(np.mean(ood_flags)), 4),
            "avg_latency_ms": round(float(np.mean(latencies)), 3),
            "min_latency_ms": round(float(np.min(latencies)), 3),
            "max_latency_ms": round(float(np.max(latencies)), 3),
            "current_tps": round(tps, 1),
        }

    def format_live_entry(self, event: StreamEvent) -> str:
        """Format an event into an expressive, clean terminal status line."""
        if event.ood:
            badge = "[ANOMALY / OOD]"
        elif event.risk_level == "LOW":
            badge = "[AUTO APPROVED]"
        elif event.risk_level == "MEDIUM":
            badge = "[REQUIRES REVIEW]"
        else:
            badge = "[REJECT PREDICTION]"

        return (
            f"{badge:<19} "
            f"ID: {str(event.event_id):<10} | "
            f"Latency: {event.latency_ms:>6.2f}ms | "
            f"Trust: {event.trust_score:.4f} | "
            f"Conf: {event.confidence:.4f} | "
            f"Uncert: {event.uncertainty:.4f} | "
            f"Pred: {event.prediction}"
        )
