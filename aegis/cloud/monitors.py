"""Live validation of model predictions and business records."""

from __future__ import annotations

import re
import uuid
from datetime import date, datetime, timezone
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aegis.cloud.profiles import (
    build_profile,
    is_missing,
    is_number,
    score_row,
)
from aegis.core.exceptions import ValidationError
from aegis.recommendation.engine import RecommendationEngine
from aegis.scoring.trust import TrustScorer
from aegis.uncertainty.entropy import EntropyEstimator

Row = dict[str, Any]
Label = str | int | bool
Name = Annotated[str, Field(min_length=1, max_length=80)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Predictions -----------------------------------------------------------


class PredictionMonitorConfig(Strict):
    """What to compare a customer's model outputs with."""

    classes: list[Label] = Field(min_length=2, max_length=1000)
    baseline: list[Row] = Field(description="Sample of normal feature rows")
    approve_above: float = Field(default=0.85, gt=0, le=1)
    review_above: float = Field(default=0.60, ge=0, lt=1)

    @model_validator(mode="after")
    def _check(self) -> "PredictionMonitorConfig":
        if len({(type(c), c) for c in self.classes}) != len(self.classes):
            raise ValueError("classes must be unique")
        if self.review_above >= self.approve_above:
            raise ValueError("review_above must be lower than approve_above")
        return self


class PredictionItem(Strict):
    id: str | None = Field(default=None, max_length=200)
    features: Row
    probabilities: list[float] = Field(
        description="One probability per class, in the monitor's class order"
    )
    prediction: Label | None = Field(
        default=None, description="Defaults to the most probable class"
    )


class PredictionResult(BaseModel):
    id: str
    decision: Literal["approve", "review", "reject"]
    prediction: Label
    confidence: float
    uncertainty: float
    trust_score: float
    unusual_input: bool
    #: Probability of the outcome that must not be missed (hosted models).
    risk: float | None = None
    reasons: list[str]


_DECISIONS = {
    "Auto Approve": "approve",
    "Requires Human Review": "review",
    "Reject Prediction": "reject",
}


def _probability_matrix(items: list[PredictionItem], n_classes: int) -> np.ndarray:
    for index, item in enumerate(items):
        if len(item.probabilities) != n_classes:
            raise ValidationError(
                f"Item {index} has {len(item.probabilities)} probabilities, "
                f"but the monitor has {n_classes} classes."
            )
    matrix = np.array([item.probabilities for item in items], dtype=np.float64)
    valid = (
        np.isfinite(matrix).all(axis=1)
        & (matrix >= 0).all(axis=1)
        & (np.abs(matrix.sum(axis=1) - 1) <= 1e-3)
    )
    if not valid.all():
        raise ValidationError(
            f"Item {int(np.argmin(valid))}: probabilities must be between 0 "
            "and 1 and add up to 1."
        )
    return matrix / matrix.sum(axis=1, keepdims=True)


def validate_predictions(
    config: dict[str, Any], items: list[PredictionItem]
) -> tuple[list[PredictionResult], list[list[int]]]:
    """Score predictions. Returns the results and each row's histogram bins."""
    classes = config["classes"]
    column = {(type(label), label): i for i, label in enumerate(classes)}
    matrix = _probability_matrix(items, len(classes))
    entropy = EntropyEstimator().compute(matrix)
    cutoffs = config.get("cutoffs")  # Only hosted models have them
    costly = config.get("costly_outcome")
    scorer = TrustScorer(
        recommendation_engine=RecommendationEngine(
            config["approve_above"], config["review_above"]
        )
    )

    results, bins = [], []
    for index, item in enumerate(items):
        if item.prediction is None:
            chosen = int(matrix[index].argmax())
        else:
            key = (type(item.prediction), item.prediction)
            if key not in column:
                raise ValidationError(
                    f"Item {index}: prediction {item.prediction!r} is not one "
                    "of the monitor's classes."
                )
            chosen = column[key]

        row = score_row(config["profile"], item.features)
        confidence = float(matrix[index, chosen])
        trust = scorer.compute(
            confidence=confidence,
            entropy=float(entropy[index]),
            ood_score=row.risk,
            is_ood=row.unusual,
        )
        reasons = list(row.reasons)
        if chosen != int(matrix[index].argmax()):
            reasons.append("The prediction is not the most probable class")
        if cutoffs is None:
            decision = _DECISIONS[trust.recommendation.value]
        else:
            limit = cutoffs[classes[chosen]]
            sure = limit is not None and confidence >= limit
            decision = "approve" if sure and not row.unusual else "review"
        if decision != "approve" and not reasons:
            reasons.append("The model is not sure enough to decide this alone")
        results.append(
            PredictionResult(
                id=item.id or uuid.uuid4().hex,
                decision=decision,
                prediction=classes[chosen],
                confidence=round(confidence, 6),
                uncertainty=round(float(entropy[index]), 6),
                trust_score=round(trust.trust_score, 6),
                unusual_input=row.unusual,
                risk=None
                if costly is None
                else round(float(matrix[index, classes.index(costly)]), 6),
                reasons=reasons,
            )
        )
        bins.append(row.bins)
    return results, bins


# --- Records ---------------------------------------------------------------


class FieldRule(Strict):
    """What a field must look like."""

    type: Literal["number", "integer", "string", "boolean", "datetime"]
    required: bool = True
    min: float | None = None
    max: float | None = None
    max_length: int | None = Field(default=None, ge=1)
    allowed: list[str | float] | None = Field(default=None, min_length=1, max_length=1000)
    format: Literal["email", "uuid", "url", "date"] | None = None
    max_age_seconds: float | None = Field(
        default=None, gt=0, description="Reject older timestamps as stale"
    )

    @model_validator(mode="after")
    def _applicable(self) -> "FieldRule":
        numeric = self.type in ("number", "integer")
        if (self.min is not None or self.max is not None) and not numeric:
            raise ValueError("min and max apply to numbers only")
        if None not in (self.min, self.max) and self.min > self.max:
            raise ValueError("min must not be greater than max")
        if (self.format or self.max_length) and self.type != "string":
            raise ValueError("format and max_length apply to strings only")
        if self.max_age_seconds and self.type != "datetime":
            raise ValueError("max_age_seconds applies to datetimes only")
        if self.allowed and self.type in ("boolean", "datetime"):
            raise ValueError("allowed applies to strings and numbers only")
        return self


class RecordMonitorConfig(Strict):
    rules: dict[Name, FieldRule] = Field(default_factory=dict, max_length=200)
    allow_unknown_fields: bool = True
    baseline: list[Row] | None = Field(
        default=None, description="Sample of normal records, to detect anomalies"
    )

    @model_validator(mode="after")
    def _not_empty(self) -> "RecordMonitorConfig":
        if not self.rules and not self.baseline:
            raise ValueError("Provide rules, a baseline, or both")
        return self


class RecordItem(Strict):
    id: str | None = Field(default=None, max_length=200)
    data: Row


class RecordResult(BaseModel):
    id: str
    status: Literal["valid", "unusual", "invalid"]
    errors: list[str]
    warnings: list[str]


_EMAIL = re.compile(r"[^@\s]{1,64}@[^@\s.]+(?:\.[^@\s.]+)+")
#: Accepted clock difference between the sender and this service.
_FUTURE_TOLERANCE_SECONDS = 300


def _matches_format(value: str, name: str) -> bool:
    if name == "email":
        return len(value) <= 254 and _EMAIL.fullmatch(value) is not None
    try:
        if name == "uuid":
            uuid.UUID(value)
        elif name == "date":
            date.fromisoformat(value)
        else:
            parts = urlsplit(value)
            return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False
    return True


def _check_datetime(name: str, value: Any, rule: FieldRule, now: datetime) -> str | None:
    if not isinstance(value, str):
        return f"{name} must be an ISO 8601 timestamp"
    try:
        # Python 3.10 does not accept the "Z" suffix
        moment = datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", value))
    except ValueError:
        return f"{name} must be an ISO 8601 timestamp"
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    age = (now - moment).total_seconds()
    if rule.max_age_seconds is not None:
        if age > rule.max_age_seconds:
            return f"{name} is stale: {int(age)} seconds old"
        if age < -_FUTURE_TOLERANCE_SECONDS:
            return f"{name} is in the future"
    return None


def _check_field(name: str, value: Any, rule: FieldRule, now: datetime) -> str | None:
    """Return what is wrong with a value, or None."""
    if rule.type == "datetime":
        return _check_datetime(name, value, rule, now)
    if rule.type == "boolean":
        return None if isinstance(value, bool) else f"{name} must be true or false"

    if rule.type == "string":
        if not isinstance(value, str):
            return f"{name} must be text"
        if rule.max_length is not None and len(value) > rule.max_length:
            return f"{name} is longer than {rule.max_length} characters"
        if rule.format and not _matches_format(value, rule.format):
            return f"{name} is not a valid {rule.format}"
    else:
        if not is_number(value):
            return f"{name} must be a number"
        if rule.type == "integer" and value != int(value):
            return f"{name} must be a whole number"
        if rule.min is not None and value < rule.min:
            return f"{name} is below {rule.min:g}"
        if rule.max is not None and value > rule.max:
            return f"{name} is above {rule.max:g}"

    if rule.allowed is not None and value not in rule.allowed:
        return f"{name} is not one of the allowed values"
    return None


def validate_records(
    config: dict[str, Any],
    items: list[RecordItem],
    now: datetime | None = None,
) -> tuple[list[RecordResult], list[list[int]]]:
    """Check records against the monitor's rules and baseline."""
    now = now or datetime.now(timezone.utc)
    rules = {
        name: FieldRule.model_validate(rule)
        for name, rule in config["rules"].items()
    }
    results, bins = [], []
    for item in items:
        errors = []
        for name, rule in rules.items():
            value = item.data.get(name)
            if is_missing(value):
                if rule.required:
                    errors.append(f"{name} is required")
                continue
            problem = _check_field(name, value, rule, now)
            if problem:
                errors.append(problem)
        if not config["allow_unknown_fields"]:
            errors.extend(
                f"{name} is not an expected field"
                for name in item.data
                if name not in rules
            )

        warnings: list[str] = []
        if config["profile"] is not None:
            row = score_row(config["profile"], item.data)
            warnings = row.reasons
            bins.append(row.bins)

        results.append(
            RecordResult(
                id=item.id or uuid.uuid4().hex,
                status="invalid" if errors else "unusual" if warnings else "valid",
                errors=errors,
                warnings=warnings,
            )
        )
    return results, bins


def compile_config(
    config: PredictionMonitorConfig | RecordMonitorConfig,
) -> dict[str, Any]:
    """Turn a submitted configuration into its stored form."""
    stored = config.model_dump(mode="json", exclude={"baseline"})
    stored["profile"] = (
        build_profile(config.baseline) if config.baseline is not None else None
    )
    return stored
