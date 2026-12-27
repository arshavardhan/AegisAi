"""
Baseline profiles: what normal data looks like for one monitor.

A profile is built once from sample rows and stored as plain JSON. It then
answers two questions about live rows: is this row unusual, and has the
distribution of a field moved? No raw baseline rows are kept.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from aegis.core.exceptions import ValidationError

MIN_ROWS = 30
MAX_FIELDS = 200
_NUMERIC_BINS = 10
_MAX_LEVELS = 50
#: Share of baseline rows the unusual-value threshold may flag.
_BASELINE_FLAG_RATE = 0.01
#: Pseudo-count, so that a bin that is empty on one side stays finite.
_SMOOTHING = 0.5


def is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def is_number(value: Any) -> bool:
    # JSON integers have no size limit, but larger ones do not fit a float.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(value) < 1e300
    )


@dataclass(frozen=True)
class RowResult:
    """How one row compares with the baseline."""

    unusual: bool
    #: Distance relative to the threshold, capped at 1.
    risk: float
    reasons: list[str]
    #: Histogram bin of every profiled field.
    bins: list[int]


def _numeric_field(name: str, values: list[Any], total: int) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValidationError(f"Field '{name}' contains numbers that are too large.")
    mean, std = float(data.mean()), float(data.std())
    if std <= 1e-12 * max(abs(mean), 1.0):
        std = 0.0
    edges = np.unique(
        np.quantile(data, np.linspace(0, 1, _NUMERIC_BINS + 1)[1:-1])
    )
    counts = np.bincount(
        np.searchsorted(edges, data, side="left"), minlength=len(edges) + 1
    )
    return {
        "name": name,
        "type": "number",
        "mean": mean,
        "std": std,
        "edges": edges.tolist(),
        "counts": [*counts.tolist(), total - len(values)],
    }


def _category_field(name: str, values: list[Any], total: int) -> dict[str, Any] | None:
    counts = Counter(str(value) for value in values)
    if len(counts) > _MAX_LEVELS and len(counts) > 0.5 * len(values):
        return None  # Identifiers and free text have no useful distribution
    top = counts.most_common(_MAX_LEVELS)
    other = len(values) - sum(n for _, n in top)
    return {
        "name": name,
        "type": "category",
        "levels": [level for level, _ in top],
        "counts": [*(n for _, n in top), other, total - len(values)],
    }


def build_profile(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a JSON-serializable profile from sample rows."""
    if len(rows) < MIN_ROWS:
        raise ValidationError(f"A baseline needs at least {MIN_ROWS} rows.")

    names = list(dict.fromkeys(name for row in rows for name in row))
    if not names:
        raise ValidationError("Baseline rows have no fields.")
    if len(names) > MAX_FIELDS:
        raise ValidationError(f"At most {MAX_FIELDS} fields are supported.")

    fields = []
    for name in names:
        values = [row[name] for row in rows if not is_missing(row.get(name))]
        if not values:
            continue
        if any(isinstance(value, (dict, list)) for value in values):
            raise ValidationError(f"Field '{name}' must hold plain values.")
        if all(is_number(value) for value in values):
            fields.append(_numeric_field(name, values, len(rows)))
        else:
            field = _category_field(name, values, len(rows))
            if field is not None:
                fields.append(field)
    if not fields:
        raise ValidationError("No baseline field has a usable distribution.")

    profile = {"rows": len(rows), "threshold": 3.0, "fields": fields}
    # The largest of many Z-scores grows with the number of fields, so the
    # threshold comes from the baseline instead of being a fixed number.
    distances = [_distance(profile, row)[0] for row in rows]
    profile["threshold"] = max(
        3.0, float(np.quantile(distances, 1 - _BASELINE_FLAG_RATE))
    )
    return profile


def _distance(
    profile: Mapping[str, Any], row: Mapping[str, Any]
) -> tuple[float, str | None]:
    """Return the largest Z-score of a row and the field it belongs to."""
    worst, worst_name = 0.0, None
    for field in profile["fields"]:
        value = row.get(field["name"])
        if field["type"] != "number" or is_missing(value) or not is_number(value):
            continue
        gap = abs(float(value) - field["mean"])
        if field["std"] > 0:
            z = gap / field["std"]
        else:  # The field never varied in the baseline
            z = 0.0 if gap <= 1e-9 * max(abs(field["mean"]), 1.0) else math.inf
        if z > worst:
            worst, worst_name = z, field["name"]
    return worst, worst_name


def score_row(profile: Mapping[str, Any], row: Mapping[str, Any]) -> RowResult:
    """Compare one row with the baseline."""
    reasons: list[str] = []
    bins: list[int] = []

    for field in profile["fields"]:
        name, value = field["name"], row.get(field["name"])
        missing_bin = len(field["counts"]) - 1
        if is_missing(value):
            bins.append(missing_bin)
            if field["counts"][missing_bin] == 0:
                reasons.append(f"{name} is missing, but never was in the baseline")
        elif field["type"] == "number":
            if is_number(value):
                bins.append(bisect_left(field["edges"], value))
            else:
                bins.append(missing_bin)
                reasons.append(f"{name} is not a number")
        else:
            try:
                bins.append(field["levels"].index(str(value)))
            except ValueError:
                other_bin = missing_bin - 1
                bins.append(other_bin)
                if field["counts"][other_bin] == 0:
                    reasons.append(f"{name} has a value not seen in the baseline")

    distance, name = _distance(profile, row)
    if distance > profile["threshold"]:
        field = next(f for f in profile["fields"] if f["name"] == name)
        low, high = field["edges"][0], field["edges"][-1]
        usual = f"{low:,.6g}" if low == high else f"{low:,.6g} to {high:,.6g}"
        reasons.append(f"{name} is {float(row[name]):,.6g}; most values are {usual}")

    risk = 1.0 if reasons else min(distance / profile["threshold"], 1.0)
    return RowResult(unusual=bool(reasons), risk=risk, reasons=reasons, bins=bins)


def drift_report(
    profile: Mapping[str, Any],
    live_counts: Mapping[tuple[int, int], int],
    min_rows: int = 200,
    threshold: float = 0.25,
) -> dict[str, Any]:
    """Compare live histograms with the baseline.

    Uses the population stability index (PSI). By convention a value above
    0.25 is a major shift.

    Args:
        live_counts: Number of live rows per (field index, bin).
    """
    n_live = sum(n for (field, _), n in live_counts.items() if field == 0)
    if n_live < min_rows:
        return {
            "status": "collecting",
            "rows": n_live,
            "rows_needed": min_rows,
            "fields": [],
        }

    fields = []
    for index, field in enumerate(profile["fields"]):
        expected = np.asarray(field["counts"], dtype=np.float64)
        actual = np.array(
            [live_counts.get((index, b), 0) for b in range(len(expected))],
            dtype=np.float64,
        )
        # Bins empty on both sides carry no information.
        used = (expected + actual) > 0
        p = expected[used] + _SMOOTHING
        q = actual[used] + _SMOOTHING
        p, q = p / p.sum(), q / q.sum()
        psi = float(np.sum((q - p) * np.log(q / p)))
        fields.append(
            {"name": field["name"], "psi": round(psi, 4), "drifted": psi > threshold}
        )

    fields.sort(key=lambda item: item["psi"], reverse=True)
    drifted = any(item["drifted"] for item in fields)
    return {
        "status": "drifted" if drifted else "stable",
        "rows": n_live,
        "rows_needed": min_rows,
        "fields": fields,
    }
