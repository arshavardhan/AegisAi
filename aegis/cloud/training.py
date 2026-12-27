"""
Train a customer's classifier from their history.

A fifth of the data is set aside for testing and influences nothing. On the
rest, three algorithms and their average are compared by cross-validation.
The predictions made for held-out folds also calibrate the probabilities and
set the cut-offs, so every training row helps to do so. All numbers in the
report come from the test rows.
"""

from __future__ import annotations

import itertools
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aegis.calibration.calibrator import ProbabilityCalibrator
from aegis.cloud.profiles import build_profile, is_missing, is_number, score_row
from aegis.core.exceptions import ValidationError

Row = dict[str, Any]
SEED = 0
MIN_ROWS = 200
MAX_ROWS = 50_000
MIN_CLASS_ROWS = 20
MAX_CLASSES = 20
_BASELINE_ROWS = 5000
#: Accuracy goals offered besides the customer's own.
_GOALS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)
#: Shares of all cases for which the "riskiest first" result is reported.
_REVIEW_SHARES = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
_DAY = 86_400.0
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class TrainingOptions(BaseModel):
    """What to learn, and how careful to be."""

    model_config = ConfigDict(extra="forbid")

    use_case: Literal["fraud", "lending", "churn"] | None = Field(
        default=None, description="Where the dashboard shows the model"
    )
    target: str = Field(description="Column that holds the known outcome")
    exclude: list[str] = Field(
        default_factory=list, max_length=200, description="Columns the model must not use"
    )
    sensitive: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Never used by the model; results are compared across these groups",
    )
    time_column: str | None = Field(
        default=None, description="Test on the newest rows instead of random ones"
    )
    costly_outcome: str | None = Field(
        default=None, description="The outcome you cannot afford to miss, such as fraud"
    )
    min_accuracy: float = Field(
        default=0.95, gt=0.5, lt=1, description="Accuracy wanted for automatic decisions"
    )
    max_missed: float = Field(
        default=0.10, gt=0, lt=1, description="Share of costly outcomes that may slip through"
    )

    @model_validator(mode="after")
    def _check(self) -> "TrainingOptions":
        if self.target in {*self.exclude, *self.sensitive, self.time_column}:
            raise ValueError("The outcome column cannot also have another role")
        return self


class AverageClassifier(ClassifierMixin, BaseEstimator):
    """Average the probabilities of several classifiers."""

    def __init__(self, members: list[Pipeline]) -> None:
        self.members = members

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "AverageClassifier":
        for member in self.members:
            member.fit(X, y)
        self.classes_ = self.members[0].classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _timestamp(value: Any) -> float:
    """Return an ISO 8601 date as seconds, or NaN."""
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        return np.nan
    try:
        moment = datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", value))
    except ValueError:
        return np.nan
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


@dataclass
class HostedModel:
    """A trained classifier with its calibration. Built only by ``train``."""

    classifier: Any
    calibrator: ProbabilityCalibrator
    numeric: list[str]
    categorical: list[str]
    dates: list[str]
    classes: list[str]

    def frame(self, rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        """Convert rows into the columns and types seen in training."""
        data: dict[str, Any] = {}
        for name in self.numeric:
            data[name] = np.array(
                [
                    float(row[name]) if is_number(row.get(name)) else np.nan
                    for row in rows
                ]
            )
        # A date itself does not repeat in the future. The time between two
        # dates, the weekday and the hour do.
        times = {
            name: np.array([_timestamp(row.get(name)) for row in rows])
            for name in self.dates
        }
        for name, seconds in times.items():
            data[f"{name} (weekday)"] = np.floor(seconds / _DAY + 3) % 7
            data[f"{name} (hour)"] = np.floor(seconds % _DAY / 3600)
        for first, second in itertools.combinations(times, 2):
            data[f"days from {first} to {second}"] = (
                times[second] - times[first]
            ) / _DAY
        for name in self.categorical:
            data[name] = pd.Series(
                [
                    "(missing)" if is_missing(row.get(name)) else str(row[name])
                    for row in rows
                ],
                dtype=object,
            )
        return pd.DataFrame(data)

    @property
    def model_columns(self) -> tuple[list[str], list[str]]:
        """Names of the numeric and categorical columns of ``frame``."""
        derived = [
            *(f"{name} ({part})" for name in self.dates for part in ("weekday", "hour")),
            *(
                f"days from {first} to {second}"
                for first, second in itertools.combinations(self.dates, 2)
            ),
        ]
        return [*self.numeric, *derived], self.categorical

    def probabilities(self, rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return self.calibrator.transform(self.classifier.predict_proba(self.frame(rows)))


def _split_columns(
    rows: list[Row], options: TrainingOptions
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return numeric, categorical, date and ignored columns."""
    skip = {options.target, options.time_column, *options.exclude, *options.sensitive}
    numeric, categorical, dates, ignored = [], [], [], []
    for name in dict.fromkeys(key for row in rows for key in row):
        if name in skip:
            continue
        values = [row[name] for row in rows if not is_missing(row.get(name))]
        if any(isinstance(value, (dict, list)) for value in values):
            raise ValidationError(f"Column '{name}' must hold plain values.")
        distinct = len({str(value) for value in values})
        if distinct < 2:
            ignored.append(name)  # Constant or empty
        elif all(is_number(value) for value in values):
            numeric.append(name)
        elif np.mean([not np.isnan(_timestamp(v)) for v in values]) > 0.95:
            # More than four would give too many combinations
            (dates if len(dates) < 4 else ignored).append(name)
        elif distinct > 50 and distinct > 0.5 * len(values):
            ignored.append(name)  # Identifiers and free text
        else:
            categorical.append(name)
    return numeric, categorical, dates, ignored


def _candidates(numeric: list[str], categorical: list[str]) -> dict[str, Pipeline]:
    def encoder() -> OneHotEncoder:
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10,
            max_categories=30,
            sparse_output=False,
        )

    def filled() -> ColumnTransformer:
        """Columns without gaps, for algorithms that do not accept them."""
        return ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    numeric,
                ),
                ("categorical", encoder(), categorical),
            ]
        )

    raw = ColumnTransformer(
        [("numeric", "passthrough", numeric), ("categorical", encoder(), categorical)]
    )
    return {
        "Logistic regression": Pipeline(
            [("prepare", filled()), ("classify", LogisticRegression(max_iter=1000))]
        ),
        "Gradient boosting": Pipeline(
            [
                ("prepare", raw),
                (
                    "classify",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=300,
                        max_leaf_nodes=12,
                        min_samples_leaf=25,
                        l2_regularization=3.0,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "Extra trees": Pipeline(
            [
                ("prepare", filled()),
                (
                    "classify",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        min_samples_leaf=4,
                        max_leaf_nodes=500,
                        max_features=0.4,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def _split_rows(
    rows: list[Row], y: np.ndarray, time_column: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return row numbers for training (80%) and testing (20%)."""
    index = np.arange(len(rows))
    if time_column is None:
        train, test = train_test_split(
            index, test_size=0.2, stratify=y, random_state=SEED
        )
        return train, test

    raw = pd.Series([row.get(time_column) for row in rows], dtype=object)
    times = (
        pd.to_numeric(raw)
        if raw.map(is_number).all()
        else pd.to_datetime(raw, errors="coerce", utc=True, format="mixed")
    )
    if times.isna().any():
        raise ValidationError(
            f"Column '{time_column}' must hold a date or number in every row."
        )
    order = np.argsort(times.to_numpy(), kind="stable")
    parts = np.split(order, [int(len(order) * 0.8)])
    if any(len(np.unique(y[part])) < len(np.unique(y)) for part in parts):
        raise ValidationError(
            "Some outcomes do not occur in every period. Use more history, or "
            "leave the time column out."
        )
    return parts[0], parts[1]


def _looks_normal(rows: list[Row], profile: dict[str, Any]) -> np.ndarray:
    return np.array([not score_row(profile, row).unusual for row in rows])


def _cautious(successes: float, n: float) -> float:
    """Return the lower end of a Wilson interval (one-sided, 90%).

    A cut-off picked from many on limited rows looks better than it is. With
    few rows this bound is strict; with many it approaches the plain share.
    """
    if n <= 0:
        return 0.0
    z = 1.2816
    share = successes / n
    centre = share + z * z / (2 * n)
    margin = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return float((centre - margin) / (1 + z * z / n))


def _choose_cutoffs(
    p: np.ndarray,
    normal: np.ndarray,
    actual: np.ndarray,
    classes: list[str],
    goal: float,
    costly: str | None,
    max_missed: float,
) -> dict[str, float | None]:
    """Return how sure the model must be of each outcome to decide alone.

    Each outcome gets the lowest cut-off at which decisions for it reach the
    goal. For the other outcomes, few enough costly cases may slip through.
    ``None`` means that a person always decides.
    """
    predicted = p.argmax(axis=1)
    confidence = p.max(axis=1)
    n_costly = int((actual == costly).sum()) if costly is not None else 0
    # Cases that slip through can do so in any of the harmless outcomes.
    allowed = max_missed / max(len(classes) - 1, 1)
    result: dict[str, float | None] = {}

    for index, label in enumerate(classes):
        result[label] = None
        mine = (predicted == index) & normal
        if not mine.any():
            continue
        for cutoff in np.unique(np.quantile(confidence[mine], np.linspace(0, 0.99, 100))):
            automatic = mine & (confidence >= cutoff)
            n = int(automatic.sum())
            if _cautious((actual[automatic] == label).sum(), n) < goal:
                continue
            if costly is not None and label != costly:
                slipped = int((actual[automatic] == costly).sum())
                if 1 - _cautious(n_costly - slipped, n_costly) > allowed:
                    continue
            result[label] = round(float(cutoff), 6)
            break
    return result


def _apply_cutoffs(
    p: np.ndarray, normal: np.ndarray, classes: list[str], cutoffs: dict[str, float | None]
) -> np.ndarray:
    """Return which cases are decided automatically."""
    limits = np.array(
        [np.inf if cutoffs[c] is None else cutoffs[c] for c in classes], dtype=float
    )
    return normal & (p.max(axis=1) >= limits[p.argmax(axis=1)])


def _automation(
    automatic: np.ndarray, predicted: np.ndarray, actual: np.ndarray, costly: str | None
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "automatic": round(float(automatic.mean()), 4),
        "accuracy": round(float((predicted == actual)[automatic].mean()), 4)
        if automatic.any()
        else None,
        "missed": None,
    }
    if costly is not None:
        slipped = automatic & (actual == costly) & (predicted != costly)
        result["missed"] = round(float(slipped.sum() / max((actual == costly).sum(), 1)), 4)
    return result


def _riskiest_first(risk: np.ndarray, is_costly: np.ndarray) -> list[dict[str, Any]]:
    """What a team finds when it checks the riskiest cases first."""
    found = np.cumsum(is_costly[np.argsort(-risk, kind="stable")])
    result = []
    for share in _REVIEW_SHARES:
        n = int(round(share * len(risk)))
        if n >= 5:
            result.append(
                {
                    "share": share,
                    "cases": n,
                    "found": round(float(found[n - 1] / found[-1]), 4),
                    "precision": round(float(found[n - 1] / n), 4),
                }
            )
    return result


def _group_report(
    rows: list[Row],
    sensitive: list[str],
    predicted: np.ndarray,
    actual: np.ndarray,
    automatic: np.ndarray,
    classes: list[str],
) -> list[dict[str, Any]]:
    report = []
    for name in sensitive:
        values = np.array([str(row.get(name)) for row in rows], dtype=object)
        for value in sorted(set(values)):
            group = values == value
            if group.sum() < 30:
                continue  # Too few rows to compare
            report.append(
                {
                    "column": name,
                    "group": value,
                    "rows": int(group.sum()),
                    "accuracy": round(float((predicted == actual)[group].mean()), 4),
                    "automatic": round(float(automatic[group].mean()), 4),
                    "predicted": {
                        c: round(float((predicted[group] == c).mean()), 4) for c in classes
                    },
                }
            )
    return report


def train(
    rows: list[Row], options: TrainingOptions
) -> tuple[HostedModel, dict[str, Any], dict[str, Any]]:
    """Train, calibrate and test a model.

    Returns:
        The model, the monitor configuration to score it with, and a report.
    """
    if len(rows) > MAX_ROWS:
        raise ValidationError(f"At most {MAX_ROWS:,} rows are supported.")
    known = [row for row in rows if not is_missing(row.get(options.target))]
    if len(known) < MIN_ROWS:
        raise ValidationError(
            f"Training needs at least {MIN_ROWS} rows with a known outcome in "
            f"column '{options.target}'. There are {len(known)}."
        )
    columns = {key for row in known for key in row}
    for name in {*options.sensitive, *options.exclude, options.time_column} - {None}:
        if name not in columns:
            raise ValidationError(f"There is no column '{name}'.")

    y = np.array([str(row[options.target]) for row in known], dtype=object)
    labels, counts = np.unique(y, return_counts=True)
    if not 2 <= len(labels) <= MAX_CLASSES:
        raise ValidationError(
            f"The outcome must have 2 to {MAX_CLASSES} different values, "
            f"but '{options.target}' has {len(labels)}."
        )
    if counts.min() < MIN_CLASS_ROWS:
        raise ValidationError(
            f"Each outcome needs at least {MIN_CLASS_ROWS} rows. "
            f"'{labels[counts.argmin()]}' has {counts.min()}."
        )
    if options.costly_outcome is not None and options.costly_outcome not in labels:
        raise ValidationError(
            f"'{options.costly_outcome}' does not occur in '{options.target}'."
        )

    train_i, test_i = _split_rows(known, y, options.time_column)
    train_rows = [known[i] for i in train_i]
    test_rows = [known[i] for i in test_i]
    y_train, actual = y[train_i], y[test_i]
    numeric, categorical, dates, ignored = _split_columns(train_rows, options)
    if not numeric and not categorical and not dates:
        raise ValidationError("There is no usable column to learn from.")

    classes = [str(label) for label in labels]
    label_array = np.array(classes, dtype=object)
    model = HostedModel(
        None, ProbabilityCalibrator(), numeric, categorical, dates, classes
    )
    X_train, X_test = model.frame(train_rows), model.frame(test_rows)

    # --- Choose an algorithm, calibrate it, and set the cut-offs ---
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates: dict[str, Any] = _candidates(*model.model_columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held_out = {
            name: cross_val_predict(
                candidate, X_train, y_train, cv=folds, method="predict_proba"
            )
            for name, candidate in candidates.items()
        }
        held_out["Average of three algorithms"] = np.mean(list(held_out.values()), axis=0)
        candidates["Average of three algorithms"] = AverageClassifier(
            list(candidates.values())
        )
        losses = {
            name: log_loss(y_train, p, labels=classes) for name, p in held_out.items()
        }
        best = min(losses, key=losses.get)
        model.classifier = candidates[best].fit(X_train, y_train)
    model.calibrator.fit(held_out[best], y_train, classes=classes)
    train_p = model.calibrator.transform(held_out[best])

    used = [*numeric, *categorical]
    profile = build_profile(
        [{name: row.get(name) for name in used} for row in train_rows[-_BASELINE_ROWS:]]
    )
    train_normal = _looks_normal(train_rows, profile)
    test_normal = _looks_normal(test_rows, profile)
    costly = options.costly_outcome

    # --- Report, on the test rows only ---
    test_p = model.probabilities(test_rows)
    predicted = label_array[test_p.argmax(axis=1)]
    levels = []
    for goal in sorted({*_GOALS, options.min_accuracy}):
        cutoffs = _choose_cutoffs(
            train_p, train_normal, y_train, classes, goal, costly, options.max_missed
        )
        automatic = _apply_cutoffs(test_p, test_normal, classes, cutoffs)
        levels.append(
            {
                "goal": goal,
                "cutoffs": cutoffs,
                **_automation(automatic, predicted, actual, costly),
            }
        )
    chosen = next(level for level in levels if level["goal"] == options.min_accuracy)
    config: dict[str, Any] = {
        "classes": classes,
        "approve_above": 1.0,
        "review_above": 0.0,
        "goal": options.min_accuracy,
        "cutoffs": chosen["cutoffs"],
        "costly_outcome": costly,
        "profile": profile,
    }

    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    sample = np.random.default_rng(SEED).permutation(len(test_i))[:1000]
    importance = permutation_importance(
        model.classifier, X_test.iloc[sample], actual[sample],
        scoring="neg_log_loss", n_repeats=3, random_state=SEED,
    ).importances_mean
    ranked = sorted(zip(X_test.columns, importance, strict=True), key=lambda pair: -pair[1])

    notes = []
    test_loss = log_loss(actual, test_p, labels=classes)
    prior_loss = log_loss(actual, dummy.predict_proba(X_test), labels=classes)
    if test_loss >= prior_loss * 0.98:
        notes.append(
            "The model is hardly better than guessing. These columns may not "
            "explain the outcome."
        )
    if (predicted == actual).mean() > 0.995 and counts.min() / len(y) > 0.01:
        notes.append(
            "The model is almost perfect, which usually means that a column "
            f"gives the outcome away. Check '{ranked[0][0]}' and exclude it if "
            "it is only known afterwards."
        )
    if chosen["automatic"] < 0.05:
        easier = [
            level for level in levels
            if level["goal"] < options.min_accuracy and level["automatic"] >= 0.10
        ]
        notes.append(
            f"At {options.min_accuracy:.0%} accuracy almost every case needs a person."
            + (
                f" With a goal of {easier[-1]['goal']:.0%}, "
                f"{easier[-1]['automatic']:.0%} could be decided automatically."
                if easier
                else " Use the model to decide which cases to check first."
            )
        )
    elif chosen["accuracy"] < options.min_accuracy - 0.01 or (
        (chosen["missed"] or 0) > options.max_missed
    ):
        notes.append(
            "On the test cases the result was slightly below your goal. Choose a "
            "stricter one or add history before relying on it."
        )

    metrics: dict[str, Any] = {
        "accuracy": round(float((predicted == actual).mean()), 4),
        "guessing_accuracy": round(float((actual == dummy.predict(X_test)).mean()), 4),
        "log_loss": round(float(test_loss), 4),
        "guessing_log_loss": round(float(prior_loss), 4),
    }
    riskiest = None
    if costly is not None or len(classes) == 2:
        positive = costly or classes[1]
        risk = test_p[:, classes.index(positive)]
        metrics["auc"] = round(float(roc_auc_score(actual == positive, risk)), 4)
        metrics["average_precision"] = round(
            float(average_precision_score(actual == positive, risk)), 4
        )
        riskiest = {
            "outcome": positive,
            "usual": round(float((actual == positive).mean()), 4),
            "points": _riskiest_first(risk, actual == positive),
        }
    automatic = _apply_cutoffs(test_p, test_normal, classes, chosen["cutoffs"])
    report = {
        "algorithm": best,
        "rows": {"train": len(train_rows), "test": len(test_rows)},
        "outcomes": {str(k): int(v) for k, v in zip(labels, counts, strict=True)},
        "metrics": metrics,
        "levels": levels,
        "riskiest_first": riskiest,
        "per_outcome": [
            {
                "outcome": c,
                "rows": int((actual == c).sum()),
                "recognised": round(float((predicted[actual == c] == c).mean()), 4),
            }
            for c in classes
        ],
        "influences": [
            {"column": name, "importance": round(float(value), 5)}
            for name, value in ranked[:10]
            if value > 0
        ],
        "groups": _group_report(
            test_rows, options.sensitive, predicted, actual, automatic, classes
        ),
        "ignored_columns": ignored,
        "notes": notes,
    }
    return model, config, report
