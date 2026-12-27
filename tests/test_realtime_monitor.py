"""
Unit tests for AegisAI RealtimeMonitor and StreamEvent.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.monitoring import RealtimeMonitor, StreamEvent


@pytest.fixture
def fitted_aegis():
    X, y = make_classification(n_samples=100, n_features=4, random_state=42)
    clf = LogisticRegression(random_state=42)
    clf.fit(X, y)
    aegis = AegisModel(clf)
    aegis.fit(X)
    return aegis, X


def test_stream_event_dataclass():
    event = StreamEvent(
        event_id="evt_1",
        timestamp=time.time(),
        timestamp_iso="2026-09-11T08:00:00Z",
        latency_ms=0.45,
        prediction=1,
        confidence=0.92,
        uncertainty=0.15,
        ood=False,
        ood_score=0.25,
        trust_score=0.88,
        risk_level="LOW",
        recommendation="Auto Approve",
        input_data={"feature_1": 1.5},
    )

    d = event.to_dict()
    assert d["event_id"] == "evt_1"
    assert d["latency_ms"] == 0.45
    assert "Event #evt_1" in event.summary()


def test_realtime_monitor_process_sample(fitted_aegis):
    aegis, X = fitted_aegis
    monitor = RealtimeMonitor(aegis, window_size=50)

    sample = X[0]
    event = monitor.process_sample(sample, event_id="test_01")

    assert event.event_id == "test_01"
    assert event.latency_ms > 0.0
    assert 0.0 <= event.trust_score <= 1.0
    assert 0.0 <= event.confidence <= 1.0
    assert 0.0 <= event.uncertainty <= 1.0
    assert event.risk_level in {"LOW", "MEDIUM", "HIGH"}
    assert monitor.total_events == 1


def test_realtime_monitor_rolling_metrics(fitted_aegis):
    aegis, X = fitted_aegis
    monitor = RealtimeMonitor(aegis, window_size=10)

    for i in range(15):
        monitor.process_sample(X[i % len(X)])

    assert monitor.total_events == 15
    metrics = monitor.get_metrics()
    assert metrics["total_events"] == 15
    assert metrics["current_window_count"] == 10
    assert metrics["window_size"] == 10
    assert 0.0 <= metrics["rolling_trust_score"] <= 1.0
    assert metrics["avg_latency_ms"] > 0.0


def test_realtime_monitor_on_alert_trigger(fitted_aegis):
    aegis, X = fitted_aegis
    alerts = []

    def alert_cb(evt: StreamEvent):
        alerts.append(evt)

    monitor = RealtimeMonitor(aegis, window_size=50, on_alert=alert_cb)

    # Process normal sample - should not trigger alert if LOW/MEDIUM and not OOD
    monitor.process_sample(X[0])

    # Inject extreme OOD outlier
    outlier = np.array([9999.0, -9999.0, 8888.0, -8888.0])
    outlier_event = monitor.process_sample(outlier, event_id="outlier_01")

    assert outlier_event.ood is True or outlier_event.risk_level == "HIGH"
    assert len(alerts) >= 1
    assert alerts[-1].event_id == "outlier_01"


def test_realtime_monitor_streaming_generator(fitted_aegis):
    aegis, X = fitted_aegis
    monitor = RealtimeMonitor(aegis, window_size=20)

    stream_data = list(X[:5])
    events = list(monitor.stream(stream_data, delay=0.0, print_live=False))

    assert len(events) == 5
    assert events[0].event_id == "evt_1"
    assert events[4].event_id == "evt_5"


def test_realtime_monitor_streaming_dataframe(fitted_aegis):
    aegis, X = fitted_aegis
    monitor = RealtimeMonitor(aegis, window_size=20)

    df = pd.DataFrame(X[:4], columns=[f"f_{i}" for i in range(4)])
    events = list(monitor.stream(df, delay=0.0, print_live=False))

    assert len(events) == 4
    assert isinstance(events[0].input_data, dict)


def test_realtime_monitor_format_live_entry(fitted_aegis):
    aegis, X = fitted_aegis
    monitor = RealtimeMonitor(aegis)

    event = monitor.process_sample(X[0], event_id="fmt_01")
    line = monitor.format_live_entry(event)

    assert "ID: fmt_01" in line
    assert "Latency:" in line
    assert "Trust:" in line
