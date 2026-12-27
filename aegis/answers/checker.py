"""
Judge AI answers: which sentences are not backed by the sources?

The model behind it is a set of decision trees, stored as plain numbers, so
that it loads without running code and works with every scikit-learn version.
It was trained by ``benchmarks/train_answers.py`` on answers of six language
models in which people had marked every unsupported passage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from aegis.answers.features import FEATURES, Sources, sentence_features
from aegis.answers.safety import Issue, find_issues, is_refusal

_FLIP = FEATURES.index("negation_flip")
_MODEL_FILE = Path(__file__).with_name("model.npz")
#: Longer sources are cut, to bound the time one answer can take.
MAX_SOURCE_CHARS = 200_000

#: Risk from which an answer needs a person, for each strictness.
STRICTNESS = {"careful": 0.10, "balanced": 0.20, "lenient": 0.35}
#: Risk from which an answer should not be shown at all.
REJECT_ABOVE = 0.60


class _Trees:
    """Evaluates gradient-boosted decision trees with numpy."""

    def __init__(self, data: Any) -> None:
        if list(data["features"]) != list(FEATURES):
            raise RuntimeError("model.npz does not fit this version of the features.")
        self.feature, self.threshold = data["feature"], data["threshold"]
        self.left, self.right = data["left"], data["right"]
        self.value, self.roots = data["value"], data["roots"]
        self.start = float(data["start"])

    def probability(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        node = np.tile(self.roots, (len(X), 1))
        rows = np.arange(len(X))[:, None]
        while (inner := self.left[node] >= 0).any():
            smaller = X[rows, self.feature[node]] <= self.threshold[node]
            node = np.where(inner, np.where(smaller, self.left[node], self.right[node]), node)
        return 1 / (1 + np.exp(-(self.start + self.value[node].sum(axis=1))))


@cache
def _model() -> _Trees:
    with np.load(_MODEL_FILE, allow_pickle=False) as data:
        return _Trees(data)


@dataclass(frozen=True)
class Sentence:
    """One sentence of an answer, and how likely it is to be unsupported."""

    text: str
    start: int
    end: int
    risk: float
    reasons: list[str]


@dataclass(frozen=True)
class AnswerReport:
    """The result for one answer."""

    #: approve, review, reject, or unchecked when no source was given.
    decision: str
    #: Highest risk of any sentence. None without a source.
    risk: float | None
    sentences: list[Sentence]
    issues: list[Issue]
    refused: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quoted(items: Sequence[str], limit: int = 4) -> str:
    return ", ".join(f"“{item}”" for item in items[:limit])


def _reasons(missing: dict[str, list[str]], features: np.ndarray) -> list[str]:
    reasons = []
    if features[_FLIP] > 0.6:
        reasons.append("Seems to say the opposite of the sources")
    if missing["numbers"]:
        reasons.append(f"Not in the sources: {_quoted(missing['numbers'])}")
    if missing["names"]:
        reasons.append(f"Name not in the sources: {_quoted(missing['names'])}")
    if missing["words"]:
        reasons.append(f"Words not in the sources: {_quoted(missing['words'])}")
    return reasons or ["The words are in the sources, but not together in this way"]


def check_answer(
    answer: str,
    sources: str | Sequence[str] = (),
    question: str = "",
    strictness: str = "balanced",
) -> AnswerReport:
    """Check an AI answer.

    Args:
        answer: What the AI said.
        sources: The texts it should rely on, such as retrieved documents.
        question: What it was asked.
        strictness: "careful", "balanced" or "lenient".
    """
    texts = [sources] if isinstance(sources, str) else list(sources)
    texts = [text for text in texts if text.strip()]
    issues = find_issues(answer, question, texts)
    refused = is_refusal(answer)

    sentences: list[Sentence] = []
    risk = None
    if texts:
        spans, X, missing = sentence_features(
            answer, Sources.join(texts, MAX_SOURCE_CHARS), question
        )
        risks = _model().probability(X)
        for (start, end), value, parts, row in zip(spans, risks, missing, X, strict=True):
            sentences.append(
                Sentence(
                    answer[start:end], start, end, round(float(value), 4),
                    _reasons(parts, row) if value >= STRICTNESS[strictness] else [],
                )
            )
        risk = round(float(risks.max(initial=0.0)), 4)

    if any(issue.severe for issue in issues) or (risk or 0) >= REJECT_ABOVE:
        decision = "reject"
    elif issues or (risk or 0) >= STRICTNESS[strictness]:
        decision = "review"
    else:
        decision = "unchecked" if risk is None else "approve"
    return AnswerReport(decision, risk, sentences, issues, refused)
