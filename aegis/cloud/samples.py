"""
Synthetic sample data, so that every solution can be tried at once.

The rows are generated, describe nobody, and say nothing about how well a
model would do on real data.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

Row = dict[str, Any]
_START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _chance(rng: np.random.Generator, logit: float) -> bool:
    return bool(rng.uniform() < 1 / (1 + np.exp(-logit)))


def lending(rng: np.random.Generator, n: int = 3000) -> list[Row]:
    rows = []
    for i in range(n):
        income = float(np.round(rng.lognormal(10.8, 0.5), -2))
        amount = float(np.round(rng.lognormal(12.0, 0.7), -3))
        score = int(np.clip(rng.normal(690, 70), 300, 900))
        late = int(rng.poisson(0.5))
        ratio = amount / (income * 12)
        logit = -2.6 + 1.6 * ratio + 0.9 * late - 0.016 * (score - 690)
        rows.append(
            {
                "application_id": f"L{i:05d}",
                "monthly_income": income,
                "loan_amount": amount,
                "credit_score": score,
                "late_payments": late,
                "years_employed": round(float(rng.gamma(2, 2.5)), 1),
                "employment": str(rng.choice(["salaried", "self-employed", "contract"], p=[0.6, 0.3, 0.1])),
                "purpose": str(rng.choice(["home", "vehicle", "education", "business"])),
                "gender": str(rng.choice(["female", "male"])),
                "outcome": "default" if _chance(rng, logit) else "repaid",
            }
        )
    return rows


def fraud(rng: np.random.Generator, n: int = 6000) -> list[Row]:
    rows = []
    for i in range(n):
        is_fraud = rng.uniform() < 0.03
        rows.append(
            {
                "transaction_id": f"T{i:06d}",
                "sent_at": (_START + timedelta(minutes=20 * i)).isoformat(),
                "amount": round(float(rng.lognormal(8.4 if is_fraud else 6.8, 1.0)), 2),
                "hour": int(rng.choice([0, 1, 2, 3, 23]) if is_fraud and rng.uniform() < 0.6 else rng.integers(6, 23)),
                "payments_last_hour": int(rng.poisson(4 if is_fraud else 0.6)),
                "new_device": "yes" if rng.uniform() < (0.7 if is_fraud else 0.08) else "no",
                "method": str(rng.choice(["upi", "card", "netbanking"], p=[0.6, 0.3, 0.1])),
                "account_age_days": int(rng.exponential(90 if is_fraud else 700)),
                "label": "fraud" if is_fraud else "genuine",
            }
        )
    return rows


def churn(rng: np.random.Generator, n: int = 3000) -> list[Row]:
    rows = []
    for i in range(n):
        tenure = int(rng.integers(0, 72))
        contract = str(rng.choice(["monthly", "yearly", "two years"], p=[0.55, 0.25, 0.2]))
        tickets = int(rng.poisson(1.2))
        price = round(max(float(rng.normal(900, 300)), 199.0), 2)
        logit = (
            -0.9 - 0.045 * tenure + 0.55 * tickets + 0.0012 * (price - 900)
            + {"monthly": 1.2, "yearly": -0.6, "two years": -1.6}[contract]
        )
        rows.append(
            {
                "customer_id": f"C{i:05d}",
                "months_as_customer": tenure,
                "contract": contract,
                "monthly_price": price,
                "support_tickets": tickets,
                "autopay": str(rng.choice(["yes", "no"])),
                "status": "left" if _chance(rng, logit) else "stayed",
            }
        )
    return rows


def orders(rng: np.random.Generator, n: int = 400) -> list[Row]:
    """Orders with typical export problems in some rows."""
    rows: list[Row] = []
    for i in range(n):
        quantity = int(rng.integers(1, 6))
        rows.append(
            {
                "order_id": f"O{i:05d}",
                "ordered_at": (_START + timedelta(hours=3 * i)).isoformat(),
                "email": f"buyer{i}@example.com",
                "city": str(rng.choice(["Mumbai", "Pune", "Delhi", "Chennai"])),
                "quantity": quantity,
                "price": round(max(float(rng.normal(650, 120)), 99.0), 2),
                "status": str(rng.choice(["paid", "shipped", "delivered"])),
            }
        )
    rows[20]["price"] = -650.0
    rows[55]["email"] = "buyer55-at-example.com"
    rows[90]["quantity"] = 5000
    rows[130]["ordered_at"] = "31/02/2026"
    rows[170]["price"] = None
    rows[210]["city"] = "Pnue"
    rows[260]["order_id"] = rows[259]["order_id"]
    rows[300] = dict(rows[299])
    return rows


SAMPLES: dict[str, Callable[[np.random.Generator], list[Row]]] = {
    "lending": lending,
    "fraud": fraud,
    "churn": churn,
    "orders": orders,
}


def sample(name: str) -> list[Row]:
    """Return a sample data set. The same name always gives the same rows."""
    return SAMPLES[name](np.random.default_rng(7))
