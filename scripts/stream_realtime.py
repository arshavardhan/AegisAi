"""
Generic real-time streaming benchmark script for AegisAI.

Evaluates incoming events in real time with sub-millisecond latency tracking,
rolling metrics, and instant anomaly alerts on any machine-learning model.

Usage:
    python scripts/stream_realtime.py
    python scripts/stream_realtime.py --model-path ./models/production.aegis --events 50 --delay 0.03
"""

from __future__ import annotations

import argparse
import os
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from aegis import AegisModel
from aegis.monitoring import RealtimeMonitor, StreamEvent


def setup_benchmark_model() -> tuple[AegisModel, np.ndarray]:
    """Train and fit a reference benchmark classification model."""
    X, y = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_classes=2,
        random_state=42,
    )
    clf = LogisticRegression(random_state=42)
    clf.fit(X, y)

    aegis = AegisModel(clf)
    aegis.fit(X)
    aegis.calibrate(X, y, method="sigmoid")
    return aegis, X


def generate_streaming_events(n_events: int, n_features: int = 6) -> list[np.ndarray]:
    """Generate a sequence of live incoming samples, including random outliers."""
    np.random.seed(123)
    events = []
    for i in range(n_events):
        # 10% chance of an out-of-distribution anomaly event
        if (i + 1) % 10 == 0:
            sample = np.random.normal(loc=15.0, scale=3.0, size=n_features)
        else:
            sample = np.random.normal(loc=0.0, scale=1.0, size=n_features)
        events.append(sample)
    return events


def main():
    parser = argparse.ArgumentParser(description="AegisAI Real-Time Stream Benchmark")
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv("AEGIS_MODEL_PATH"),
        help="Path to saved .aegis model bundle artifact.",
    )
    parser.add_argument(
        "--events",
        type=int,
        default=25,
        help="Number of streaming events to simulate (default: 25).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Simulated arrival delay in seconds between events (default: 0.05).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=50,
        help="Rolling window size for metrics (default: 50).",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("  AEGISAI REAL-TIME STREAMING BENCHMARK")
    print("=" * 80)

    if args.model_path:
        print(f"Loading production model from: {args.model_path}")
        model = AegisModel.load(args.model_path)
    else:
        print("Initializing clean, generic classification benchmark model...")
        model, _ = setup_benchmark_model()

    print(f"  Framework    : {model.wrapper.framework}")
    print(f"  Is Fitted    : {model.is_fitted}")
    print(f"  Is Calibrated: {model.is_calibrated}")

    anomaly_count = 0

    def on_alert(event: StreamEvent):
        nonlocal anomaly_count
        anomaly_count += 1
        print(f"\n      >>> [ALERT TRIGGERED] Event #{event.event_id}")
        print(f"          Risk: {event.risk_level} | OOD: {event.ood} (OOD Score: {event.ood_score:.4f}) | Trust: {event.trust_score:.4f}\n")

    monitor = RealtimeMonitor(
        model=model,
        window_size=args.window_size,
        on_alert=on_alert,
    )

    print(f"\nStreaming {args.events} live incoming events (delay: {args.delay}s)...")
    print("-" * 80)

    n_features = (
        len(model.feature_names)
        if model.feature_names is not None
        else model.wrapper.model.n_features_in_
    )
    incoming_data = generate_streaming_events(args.events, n_features)

    for idx, sample in enumerate(incoming_data, start=1):
        event = monitor.process_sample(
            sample=sample,
            event_id=f"evt_{idx:03d}",
            input_data=sample.tolist(),
        )
        print(f"  {monitor.format_live_entry(event)}")
        if args.delay > 0:
            time.sleep(args.delay)

    print("-" * 80)

    metrics = monitor.get_metrics()
    print("\n" + "=" * 80)
    print("  STREAMING TELEMETRY SUMMARY")
    print("=" * 80)
    print(f"  Total Processed Events : {metrics['total_events']}")
    print(f"  Average Latency        : {metrics['avg_latency_ms']:.2f} ms")
    print(f"  Min / Max Latency      : {metrics['min_latency_ms']:.2f} ms / {metrics['max_latency_ms']:.2f} ms")
    print(f"  Rolling Trust Score    : {metrics['rolling_trust_score']:.4f}")
    print(f"  Rolling Confidence     : {metrics['rolling_confidence']:.4f}")
    print(f"  Rolling Uncertainty    : {metrics['rolling_uncertainty']:.4f}")
    print(f"  Rolling OOD Rate       : {metrics['rolling_ood_rate'] * 100:.1f}%")
    print(f"  Anomalies Intercepted  : {anomaly_count}")
    print("=" * 80)


if __name__ == "__main__":
    main()
