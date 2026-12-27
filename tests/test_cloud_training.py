"""Tests of model training. The sample data is synthetic with known patterns."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("asyncpg")

from aegis.cloud.samples import sample  # noqa: E402
from aegis.cloud.training import TrainingOptions, train  # noqa: E402
from aegis.core.exceptions import ValidationError  # noqa: E402


@pytest.fixture(scope="module")
def lending():
    return sample("lending")


def test_model_beats_guessing_and_reports_groups(lending):
    model, config, report = train(
        lending,
        TrainingOptions(target="outcome", costly_outcome="default", sensitive=["gender"]),
    )
    metrics = report["metrics"]
    assert metrics["log_loss"] < 0.9 * metrics["guessing_log_loss"]
    assert metrics["auc"] > 0.7
    assert "application_id" in report["ignored_columns"]
    assert {g["group"] for g in report["groups"]} == {"female", "male"}
    assert "gender" not in model.categorical
    assert "gender" not in {f["name"] for f in config["profile"]["fields"]}
    assert report["rows"] == {"train": 2400, "test": 600}


def test_sensitive_columns_do_not_change_predictions(lending):
    model, _, _ = train(
        lending[:1000], TrainingOptions(target="outcome", sensitive=["gender"])
    )
    row = lending[0]
    p = model.probabilities([{**row, "gender": g} for g in ("female", "male")])
    assert np.array_equal(p[0], p[1])


def test_automation_goal_holds_on_unseen_rows():
    _, _, report = train(
        sample("churn"), TrainingOptions(target="status", min_accuracy=0.88)
    )
    [level] = [x for x in report["levels"] if x["goal"] == 0.88]
    assert level["automatic"] > 0.4
    assert level["accuracy"] >= 0.88


def test_time_split_tests_on_the_newest_rows():
    rows = sample("fraud")[:3000]
    options = TrainingOptions(target="label", time_column="sent_at")
    _, _, expected = train(rows, options)
    shuffled = [rows[i] for i in np.random.default_rng(1).permutation(len(rows))]
    _, _, report = train(shuffled, options)
    assert report["rows"] == expected["rows"]
    assert report["per_outcome"] == expected["per_outcome"]


def test_warnings_about_useless_and_leaking_data():
    rng = np.random.default_rng(0)
    noise = [
        {"x": float(rng.normal()), "y": str(rng.choice(["a", "b"]))} for _ in range(600)
    ]
    _, config, report = train(noise, TrainingOptions(target="y"))
    assert any("hardly better than guessing" in note for note in report["notes"])
    assert set(config["cutoffs"].values()) == {None}  # Nothing is automated

    leaking = [{**row, "result_code": 1 if row["y"] == "a" else 2} for row in noise]
    _, _, report = train(leaking, TrainingOptions(target="y"))
    assert any("'result_code'" in note for note in report["notes"])


def test_costly_outcomes_rarely_slip_through(lending):
    options = TrainingOptions(
        target="outcome", costly_outcome="default", min_accuracy=0.7, max_missed=0.05
    )
    _, config, report = train(lending, options)
    [level] = [x for x in report["levels"] if x["goal"] == 0.7]
    assert level["missed"] <= 0.07 and level["automatic"] > 0
    assert config["cutoffs"] == level["cutoffs"]


def test_riskiest_first_beats_random_order(lending):
    options = TrainingOptions(target="outcome", costly_outcome="default")
    _, _, report = train(lending, options)
    ranking = report["riskiest_first"]
    assert ranking["outcome"] == "default"
    [top] = [p for p in ranking["points"] if p["share"] == 0.2]
    assert top["cases"] == 120 and top["found"] > 0.4
    assert top["precision"] > ranking["usual"]


def test_missing_and_unknown_values_can_be_scored(lending):
    model, _, _ = train(lending[:1000], TrainingOptions(target="outcome"))
    p = model.probabilities([{}, {"purpose": "yacht", "credit_score": "high"}])
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"target": "nothing"}, "known outcome"),
        ({"target": "application_id"}, "different values"),
        ({"target": "outcome", "costly_outcome": "stolen"}, "does not occur"),
        ({"target": "outcome", "sensitive": ["caste"]}, "no column"),
        ({"target": "outcome", "time_column": "purpose"}, "date or number"),
    ],
)
def test_unusable_requests_are_explained(lending, changes, message):
    with pytest.raises(ValidationError, match=message):
        train(lending[:600], TrainingOptions(**changes))
