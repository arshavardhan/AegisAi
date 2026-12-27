"""Tests of the file check: it finds mistakes and leaves correct data alone."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("asyncpg")

from aegis.cloud.filecheck import check_file, monitor_config  # noqa: E402
from aegis.cloud.samples import sample  # noqa: E402

CITIES = {"400001": "Mumbai", "411001": "Pune", "110001": "Delhi", "600001": "Chennai"}


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    codes = rng.choice(list(CITIES), 400)
    return [
        {
            "postcode": str(code),
            "city": CITIES[code],
            "weight": f"{rng.integers(1, 90)} kg",
            "amount": round(float(rng.normal(500, 60)), 2),
            "year": 2026,
            "department": str(rng.choice(["Accounting office", "Marketing office"])),
        }
        for code in codes
    ]


def found(rows):
    return {(p["row"] - 1, p["column"]): p["message"] for p in check_file(rows)["problems"]}


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("city", "Mumbay", "typing error"),
        ("weight", "12 lbs", "unit"),
        ("amount", "1,250.00", "thousands separator"),
        ("amount", 50000.0, "far from all other"),
        ("amount", -500.0, "negative"),
        ("amount", "N/A", "instead of being empty"),
        ("amount", None, "empty"),
        ("city", "CafÃ© road", "unreadable"),
        ("department", "Acounting office", "typing error"),
    ],
)
def test_one_mistake_is_found_and_nothing_else(rows, column, value, message):
    rows[7][column] = value
    problems = found(rows)
    assert message in problems.pop((7, column))
    assert problems == {}


def test_columns_that_disagree(rows):
    rows[7].update(postcode="400001", city="Delhi")
    assert "same postcode say “Mumbai”" in found(rows)[(7, "city")]


def test_rare_values_in_a_constant_column(rows):
    for i, year in enumerate((2062, 226, 2025)):
        rows[i]["year"] = year
    assert {(0, "year"), (1, "year"), (2, "year")} <= set(found(rows))


@pytest.mark.parametrize("name", ["lending", "churn"])
def test_correct_files_have_no_problems(name):
    assert check_file(sample(name))["problems"] == []


def test_similar_but_correct_values_are_left_alone(rows):
    rng = np.random.default_rng(1)
    names = ["Anderson"] * 30 + ["Andersen", "O'Brien", "Smith", "Smyth", "Kane", "Kang"]
    for i, row in enumerate(rows):
        row["surname"] = str(rng.choice(names))
        row["road"] = f"{i} {'4th Avenue' if i % 9 == 0 else 'Main Road'}"
        row["visits"] = int(rng.poisson(2))
        row["visits_this_week"] = max(row["visits"] - int(rng.poisson(0.05)), 0)
    assert found(rows) == {}


def test_a_word_used_for_empty_cells_is_reported_once(rows):
    for row in rows[::4]:
        row["department"] = "?"
    [(cell, message)] = found(rows).items()
    assert cell == (0, "department") and "in 100 rows" in message


def test_rules_leave_out_the_mistakes(rows):
    rows[7]["city"] = "Mumbay"
    assert monitor_config(rows)["rules"]["city"]["allowed"] == sorted(CITIES.values())
