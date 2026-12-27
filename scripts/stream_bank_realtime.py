"""
Live real-time bank transaction streaming demonstration using AegisAI RealtimeMonitor.

Simulates a high-frequency real-time financial transaction feed, evaluating
trust scores, confidence, uncertainty, and OOD anomaly detection event-by-event
with sub-millisecond telemetry.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aegis import AegisModel
from aegis.monitoring import RealtimeMonitor, StreamEvent


def generate_reference_transactions() -> tuple[pd.DataFrame, pd.Series]:
    """Generate reference historical transactions for training & OOD baseline."""
    np.random.seed(42)
    
    rows = []
    # 200 normal historical transactions
    for _ in range(50):
        rows.append({"amount": np.random.uniform(3.0, 25.0), "type_credit": 0, "type_debit": 1, "category": "Food & Dining"})
    for _ in range(50):
        rows.append({"amount": np.random.uniform(40.0, 250.0), "type_credit": 0, "type_debit": 1, "category": "Groceries"})
    for _ in range(30):
        rows.append({"amount": np.random.uniform(9.99, 29.99), "type_credit": 0, "type_debit": 1, "category": "Subscriptions"})
    for _ in range(30):
        rows.append({"amount": np.random.uniform(2500.0, 6000.0), "type_credit": 1, "type_debit": 0, "category": "Salary"})
    for _ in range(40):
        rows.append({"amount": np.random.uniform(50.0, 200.0), "type_credit": 0, "type_debit": 1, "category": "Utilities"})

    df = pd.DataFrame(rows)
    X = df[["amount", "type_credit", "type_debit"]]
    y = df["category"]
    return X, y


def generate_live_stream() -> list[dict]:
    """Generate an incoming real-time stream of live transactions."""
    return [
        {"desc": "Starbucks Coffee", "amount": 6.85, "type_credit": 0, "type_debit": 1},
        {"desc": "Whole Foods Market", "amount": 132.40, "type_credit": 0, "type_debit": 1},
        {"desc": "Spotify Premium", "amount": 11.99, "type_credit": 0, "type_debit": 1},
        {"desc": "Trader Joe's", "amount": 78.50, "type_credit": 0, "type_debit": 1},
        {"desc": "Chipotle Mexican Grill", "amount": 15.20, "type_credit": 0, "type_debit": 1},
        {"desc": "Electric Utility Bill", "amount": 112.30, "type_credit": 0, "type_debit": 1},
        {"desc": "Acme Corp Payroll Direct Deposit", "amount": 4250.00, "type_credit": 1, "type_debit": 0},
        {"desc": "Blue Bottle Coffee", "amount": 7.50, "type_credit": 0, "type_debit": 1},
        {"desc": "Netflix Subscription", "amount": 19.99, "type_credit": 0, "type_debit": 1},
        # Outlier / Anomaly Wire Transaction
        {"desc": "*** UNKNOWN OFFSHORE BROKER ***", "amount": 875000.00, "type_credit": 0, "type_debit": 1},
        {"desc": "Safeway Groceries", "amount": 89.15, "type_credit": 0, "type_debit": 1},
        {"desc": "City Water & Sewer", "amount": 65.40, "type_credit": 0, "type_debit": 1},
        {"desc": "Sweetgreen Salad", "amount": 16.45, "type_credit": 0, "type_debit": 1},
        {"desc": "Amazon Prime Video", "amount": 14.99, "type_credit": 0, "type_debit": 1},
        {"desc": "Consulting Income Deposit", "amount": 3800.00, "type_credit": 1, "type_debit": 0},
    ]


def main():
    print("=" * 75)
    print("  AEGISAI REAL-TIME TRANSACTION STREAMING MONITOR")
    print("=" * 75)

    # 1. Prepare and fit reference model
    print("[1/3] Fitting reference model on historical transactions...")
    X_ref, y_ref = generate_reference_transactions()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipeline.fit(X_ref, y_ref)

    aegis = AegisModel(pipeline)
    aegis.fit(X_ref)
    print(f"      Model Framework : {aegis.wrapper.framework}")
    print(f"      Reference Rows  : {len(X_ref)}")
    print(f"      Aegis Fitted    : {aegis.is_fitted}")

    # 2. Setup RealtimeMonitor with an alert hook
    print("\n[2/3] Initializing RealtimeMonitor with live alert triggers...")

    anomaly_alerts: list[StreamEvent] = []

    def handle_alert(event: StreamEvent):
        anomaly_alerts.append(event)
        desc = event.input_data.get("desc", "Unknown") if isinstance(event.input_data, dict) else ""
        print(f"\n      >>> [ALERT TRIGGERED] Event #{event.event_id}: '{desc}'")
        print(f"          Risk: {event.risk_level} | OOD: {event.ood} (OOD Risk: {event.ood_score:.4f}) | Trust: {event.trust_score:.4f}\n")

    monitor = RealtimeMonitor(
        model=aegis,
        window_size=50,
        on_alert=handle_alert,
    )

    # 3. Stream live transactions
    live_transactions = generate_live_stream()
    print(f"\n[3/3] Streaming {len(live_transactions)} live events (delay: 0.06s per event)...")
    print("-" * 75)

    for idx, tx in enumerate(live_transactions, start=1):
        sample = pd.DataFrame([{
            "amount": tx["amount"],
            "type_credit": tx["type_credit"],
            "type_debit": tx["type_debit"],
        }])
        event = monitor.process_sample(
            sample=sample,
            event_id=f"tx_{idx:03d}",
            input_data=tx,
        )
        # Display formatted live line
        print(f"  {monitor.format_live_entry(event)} | {tx['desc'][:25]:<25}")
        time.sleep(0.06)

    print("-" * 75)

    # 4. Telemetry metrics
    metrics = monitor.get_metrics()
    print("\n" + "=" * 75)
    print("  REAL-TIME TELEMETRY & STREAMING WINDOW SUMMARY")
    print("=" * 75)
    print(f"  Total Processed Events : {metrics['total_events']}")
    print(f"  Average Latency        : {metrics['avg_latency_ms']:.2f} ms")
    print(f"  Min / Max Latency      : {metrics['min_latency_ms']:.2f} ms / {metrics['max_latency_ms']:.2f} ms")
    print(f"  Rolling Trust Score    : {metrics['rolling_trust_score']:.4f}")
    print(f"  Rolling Confidence     : {metrics['rolling_confidence']:.4f}")
    print(f"  Rolling Uncertainty    : {metrics['rolling_uncertainty']:.4f}")
    print(f"  Rolling OOD Rate       : {metrics['rolling_ood_rate'] * 100:.1f}%")
    print(f"  Anomalies Flagged      : {len(anomaly_alerts)}")
    print("=" * 75)


if __name__ == "__main__":
    main()
