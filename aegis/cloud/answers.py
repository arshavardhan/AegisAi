"""
Watch the answers of an AI system.

Every answer is described by a few numbers, such as its risk and length.
Their distribution over the last day is compared with the weeks before. A
change shows that the AI, its prompts, its sources or its users changed, even
when nobody announced it. No example answers are needed to start.
"""

from __future__ import annotations

import uuid
from bisect import bisect_right
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from aegis.answers import AnswerReport, check_answer
from aegis.answers.safety import mask
from aegis.cloud.db import live_counts
from aegis.cloud.profiles import drift_report

#: Hours that count as "now", and as "before" for the comparison.
RECENT_HOURS = 24
HISTORY_HOURS = 24 * 28
#: Fewer answers than this say little about a change.
MIN_ANSWERS = 100

#: Text per request, which bounds the time it takes.
MAX_REQUEST_CHARS = 2_000_000

#: Name and bin edges of each number. The last bin of each is "no value".
FIELDS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("Risk of a wrong statement", (0.02, 0.05, 0.10, 0.20, 0.35, 0.60)),
    ("Share of doubtful sentences", (0.001, 0.15, 0.35, 0.65)),
    ("Length of the answer", (10, 25, 50, 100, 150, 250, 500)),
    ("Refused to answer", (0.5,)),
    ("Length of the question", (4, 8, 15, 30, 80)),
    ("Length of the sources", (50, 150, 400, 1000, 3000)),
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerItem(Strict):
    id: str | None = Field(default=None, max_length=200)
    question: str = Field(default="", max_length=20_000)
    answer: str = Field(min_length=1, max_length=20_000)
    sources: list[str] = Field(
        default_factory=list, max_length=50,
        description="The texts the answer should rely on. Without any, only private data and manipulation are checked",
    )


def text_length(items: list[AnswerItem]) -> int:
    return sum(len(i.question) + len(i.answer) + sum(map(len, i.sources)) for i in items)


class AnswerMonitorConfig(Strict):
    strictness: Literal["careful", "balanced", "lenient"] = "balanced"


class SentenceResult(BaseModel):
    text: str
    risk: float
    reasons: list[str]


class AnswerResult(BaseModel):
    id: str
    decision: Literal["approve", "review", "reject", "unchecked"]
    risk: float | None
    sentences: list[SentenceResult]
    issues: list[str]
    refused: bool


def _bins(item: AnswerItem, report: AnswerReport) -> list[int]:
    doubtful = [bool(s.reasons) for s in report.sentences]
    values = (
        report.risk,
        sum(doubtful) / len(doubtful) if doubtful else None,
        len(item.answer.split()),
        float(report.refused),
        len(item.question.split()) or None,
        sum(len(text.split()) for text in item.sources) or None,
    )
    return [
        len(edges) + 1 if value is None else bisect_right(edges, value)
        for (_, edges), value in zip(FIELDS, values, strict=True)
    ]


def validate_answers(
    config: Mapping[str, Any], items: list[AnswerItem]
) -> tuple[list[AnswerResult], list[list[int]]]:
    """Check answers. Returns the results and each answer's histogram bins."""
    results, bins = [], []
    for item in items:
        report = check_answer(item.answer, item.sources, item.question, config["strictness"])
        results.append(
            AnswerResult(
                id=item.id or uuid.uuid4().hex,
                decision=report.decision,
                risk=report.risk,
                sentences=[SentenceResult(text=s.text, risk=s.risk, reasons=s.reasons) for s in report.sentences],
                issues=[issue.message for issue in report.issues],
                refused=report.refused,
            )
        )
        bins.append(_bins(item, report))
    return results, bins


def flagged_answer(item: AnswerItem, result: AnswerResult) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    """Return what is kept of a flagged answer, without private numbers."""
    reasons = [
        *result.issues,
        *(f"“{mask(s.text)[:200]}” {'; '.join(s.reasons)}" for s in result.sentences if s.reasons),
    ]
    details = {"risk": result.risk, "reasons": [mask(reason) for reason in reasons[:20]]}
    data = {
        "question": mask(item.question)[:2000],
        "answer": mask(item.answer)[:10_000],
        "sources": mask("\n\n".join(item.sources))[:10_000],
    }
    return result.decision, result.id, details, data


async def monitor_health(pool: Any, monitor_id: uuid.UUID) -> dict[str, Any]:
    """Return drift, and whether more answers are flagged than before."""
    drift = answer_drift(
        await live_counts(pool, monitor_id, RECENT_HOURS),
        await live_counts(pool, monitor_id, HISTORY_HOURS, RECENT_HOURS),
    )
    row = await pool.fetchrow(
        """
        select coalesce(sum(total) filter (where new), 0)::bigint as total,
               coalesce(sum(flagged) filter (where new), 0)::bigint as flagged,
               coalesce(sum(total) filter (where not new), 0)::bigint as total_before,
               coalesce(sum(flagged) filter (where not new), 0)::bigint as flagged_before
        from (
            select total, flagged, hour > now() - make_interval(hours => $2) as new
            from aegis.monitor_hours
            where monitor_id = $1 and hour > now() - make_interval(hours => $3)
        ) h
        """,
        monitor_id,
        RECENT_HOURS,
        HISTORY_HOURS,
    )
    numbers = dict(row)
    return {
        "drift": drift,
        "quality": {
            **numbers,
            "worse": got_worse(
                (row["total"], row["flagged"]), (row["total_before"], row["flagged_before"])
            ),
        },
    }


def answer_drift(
    recent: Mapping[tuple[int, int], int], before: Mapping[tuple[int, int], int]
) -> dict[str, Any]:
    """Compare the answers of the last day with those of the weeks before."""
    earlier = sum(n for (field, _), n in before.items() if field == 0)
    if earlier < MIN_ANSWERS:
        return {
            "status": "collecting", "rows": earlier, "rows_needed": MIN_ANSWERS, "fields": [], "waiting_for": "history",
        }
    fields = [
        {"name": name, "counts": [before.get((i, b), 0) for b in range(len(edges) + 2)]}
        for i, (name, edges) in enumerate(FIELDS)
    ]
    return drift_report({"fields": fields}, recent, MIN_ANSWERS)


def got_worse(recent: tuple[int, int], before: tuple[int, int]) -> bool:
    """Return whether clearly more answers are flagged than before.

    Args:
        recent, before: Number of answers, and how many were flagged.
    """
    (n, bad), (m, bad_before) = recent, before
    if min(n, m) < MIN_ANSWERS:
        return False
    now, usual = bad / n, bad_before / m
    common = (bad + bad_before) / (n + m)
    error = (common * (1 - common) * (1 / n + 1 / m)) ** 0.5
    # At least five points more, and not by chance.
    return now - usual >= 0.05 and now - usual > 3 * error
