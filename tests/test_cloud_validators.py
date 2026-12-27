"""Unit tests for the live validators. No network or database needed."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pydantic import ValidationError as SchemaError

pytest.importorskip("asyncpg")

from aegis.cloud.claims import ProviderError, parse_claims, parse_verdict  # noqa: E402
from aegis.cloud.monitors import (  # noqa: E402
    PredictionItem,
    PredictionMonitorConfig,
    RecordItem,
    RecordMonitorConfig,
    compile_config,
    validate_predictions,
    validate_records,
)
from aegis.cloud.profiles import build_profile, drift_report, score_row  # noqa: E402
from aegis.core.exceptions import ValidationError  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def rows(rng, n, shift=0.0, city=("Pune", "Delhi")):
    return [
        {"amount": float(rng.normal(100 + shift, 10)), "city": str(rng.choice(city))}
        for _ in range(n)
    ]


def counts(profile, live):
    result = {}
    for row in live:
        for field, bin_ in enumerate(score_row(profile, row).bins):
            result[field, bin_] = result.get((field, bin_), 0) + 1
    return result


# --- Profiles --------------------------------------------------------------


def test_profile_is_json_and_flags_unusual_rows(rng):
    profile = json.loads(json.dumps(build_profile(rows(rng, 500)), allow_nan=False))
    assert not score_row(profile, {"amount": 105.0, "city": "Pune"}).unusual
    for row in (
        {"amount": 900.0, "city": "Pune"},
        {"amount": 100.0, "city": "Atlantis"},
        {"amount": None, "city": "Pune"},
        {"amount": "many", "city": "Pune"},
        {"amount": 10**400, "city": "Pune"},
        {},
    ):
        result = score_row(profile, row)
        assert result.unusual and result.reasons, row


def test_threshold_adapts_to_the_number_of_fields(rng):
    def wide(n):
        return [{f"f{i}": float(v) for i, v in enumerate(r)} for r in rng.normal(size=(n, 100))]

    profile = build_profile(wide(2000))
    flagged = np.mean([score_row(profile, row).unusual for row in wide(1000)])
    assert flagged < 0.04


def test_identifiers_are_not_profiled(rng):
    data = [{**row, "id": f"order-{i}"} for i, row in enumerate(rows(rng, 200))]
    profile = build_profile(data)
    assert [field["name"] for field in profile["fields"]] == ["amount", "city"]


def test_constant_field(rng):
    profile = build_profile([{"x": 0.1} for _ in range(50)])
    assert not score_row(profile, {"x": 0.1}).unusual
    assert score_row(profile, {"x": 0.2}).unusual


def test_drift(rng):
    profile = build_profile(rows(rng, 1000))
    assert drift_report(profile, counts(profile, rows(rng, 50)))["status"] == "collecting"

    stable = [
        drift_report(profile, counts(profile, rows(rng, 300)))["status"] for _ in range(30)
    ]
    assert stable == ["stable"] * 30

    moved = drift_report(profile, counts(profile, rows(rng, 300, shift=15)))
    assert moved["status"] == "drifted"
    assert moved["fields"][0]["name"] == "amount"
    assert [f["drifted"] for f in moved["fields"]] == [True, False]


def test_baseline_limits(rng):
    with pytest.raises(ValidationError, match="at least 30"):
        build_profile(rows(rng, 5))
    with pytest.raises(ValidationError, match="plain values"):
        build_profile([{"x": {"nested": 1}}] * 40)


# --- Predictions -----------------------------------------------------------


@pytest.fixture
def prediction_config(rng):
    return compile_config(
        PredictionMonitorConfig(classes=["no", "yes"], baseline=rows(rng, 500))
    )


def test_prediction_decisions(prediction_config):
    normal = {"amount": 100.0, "city": "Pune"}
    items = [
        PredictionItem(id="sure", features=normal, probabilities=[0.01, 0.99]),
        PredictionItem(id="unsure", features=normal, probabilities=[0.5, 0.5]),
        PredictionItem(id="odd", features={**normal, "amount": 1e6}, probabilities=[0, 1]),
        PredictionItem(
            id="other", features=normal, probabilities=[0.95, 0.05], prediction="yes"
        ),
    ]
    results, bins = validate_predictions(prediction_config, items)
    by_id = {r.id: r for r in results}
    assert by_id["sure"].decision == "approve"
    assert by_id["sure"].prediction == "yes"
    assert by_id["unsure"].decision == "reject"
    assert by_id["odd"].decision != "approve" and by_id["odd"].unusual_input
    assert by_id["other"].confidence == pytest.approx(0.05)
    assert all(r.reasons for r in results if r.decision != "approve")
    assert len(bins) == 4


@pytest.mark.parametrize(
    "bad",
    [
        {"probabilities": [0.5, 0.2, 0.3]},
        {"probabilities": [0.5, 0.9]},
        {"probabilities": [float("nan"), 1.0]},
        {"probabilities": [0.5, 0.5], "prediction": "maybe"},
    ],
)
def test_bad_predictions_are_rejected(prediction_config, bad):
    with pytest.raises(ValidationError):
        validate_predictions(prediction_config, [PredictionItem(features={}, **bad)])


# --- Records ---------------------------------------------------------------

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("rule", "good", "bad"),
    [
        ({"type": "number", "min": 0, "max": 9}, [0, 9, 1.5], [-1, 10, "5", True]),
        ({"type": "integer"}, [1, 2.0], [1.5, "1"]),
        ({"type": "string", "max_length": 3}, ["abc"], ["abcd", 1]),
        ({"type": "string", "allowed": ["INR", "USD"]}, ["INR"], ["inr"]),
        ({"type": "integer", "allowed": [1, 2]}, [1], [3]),
        ({"type": "string", "format": "email"}, ["a@b.co"], ["a@b", "a b@c.co"]),
        ({"type": "string", "format": "url"}, ["https://x.in/a"], ["javascript:x", "http://["]),
        ({"type": "string", "format": "date"}, ["2026-02-28"], ["2026-02-30"]),
        ({"type": "boolean"}, [True], [1, "true"]),
        (
            {"type": "datetime", "max_age_seconds": 60},
            ["2025-12-31T23:59:30Z", "2026-01-01T05:30:00+05:30", "2026-01-01T00:00:00"],
            ["2025-12-31T23:00:00Z", "2026-01-01T01:00:00Z", "soon", 5],
        ),
    ],
)
def test_record_rules(rule, good, bad):
    config = compile_config(RecordMonitorConfig(rules={"field": rule}))
    for values, expected in ((good, "valid"), (bad, "invalid")):
        for value in values:
            item = RecordItem(data={"field": value})
            [result], _ = validate_records(config, [item], NOW)
            assert result.status == expected, value


def test_required_optional_and_unknown_fields():
    config = compile_config(
        RecordMonitorConfig(
            rules={"a": {"type": "number"}, "b": {"type": "number", "required": False}},
            allow_unknown_fields=False,
        )
    )
    results, _ = validate_records(
        config, [RecordItem(data=d) for d in ({"a": 1}, {}, {"a": 1, "c": 2})]
    )
    assert [r.status for r in results] == ["valid", "invalid", "invalid"]


def test_record_anomaly(rng):
    config = compile_config(RecordMonitorConfig(baseline=rows(rng, 300)))
    [result], _ = validate_records(
        config, [RecordItem(data={"amount": 1e7, "city": "Pune"})]
    )
    assert result.status == "unusual"


def test_meaningless_rules_are_rejected():
    for rule in (
        {"type": "string", "min": 1},
        {"type": "number", "min": 2, "max": 1},
        {"type": "number", "pattern": "x"},
    ):
        with pytest.raises(SchemaError):
            RecordMonitorConfig(rules={"a": rule})
    with pytest.raises(SchemaError):
        RecordMonitorConfig()


# --- Claims ----------------------------------------------------------------


def grounded(text, *urls):
    return {
        "status": "completed",
        "steps": [
            {"type": "google_search_result", "result": [{"search_suggestions": "<b>x</b>"}]},
            {
                "type": "model_output",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {"type": "url_citation", "url": u, "title": "T"} for u in urls
                        ],
                    }
                ],
            },
        ],
    }


def test_verdict_with_sources():
    result = parse_verdict(
        "c", grounded("VERDICT: REFUTED\nBecause.", "https://a.in", "https://a.in")
    )
    assert (result.verdict, result.explanation) == ("refuted", "Because.")
    assert [s.url for s in result.sources] == ["https://a.in"]
    assert result.search_suggestions_html == ["<b>x</b>"]


def test_verdict_without_sources_is_not_trusted():
    for urls in ([], ["javascript:alert(1)"]):
        result = parse_verdict("c", grounded("VERDICT: SUPPORTED\nSee https://made.up", *urls))
        assert result.verdict == "insufficient"
        assert "made.up" not in result.explanation


def test_unusable_answers_raise():
    for body in (grounded("I think so"), grounded(""), {"steps": None}):
        with pytest.raises(ProviderError):
            parse_verdict("c", body)
    assert parse_claims('```json\n["a", "a", 3, " b "]\n```', 5) == ["a", "b"]
    with pytest.raises(ProviderError):
        parse_claims("none", 5)


def test_age_uses_the_current_time():
    config = compile_config(
        RecordMonitorConfig(rules={"t": {"type": "datetime", "max_age_seconds": 60}})
    )
    old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    [result], _ = validate_records(config, [RecordItem(data={"t": old})])
    assert "stale" in result.errors[0]
