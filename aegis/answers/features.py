"""
Compare each sentence of an AI answer with the sources it should rely on.

The features say how well a sentence is covered by the sources: which words,
numbers and names occur there, and how close together. They do not depend on
the topic, so a model trained on them can be used for other subjects.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+(?:[.,:]\d+)*")
_SENTENCE_END = re.compile(
    r"(?<=[.!?])[\"'”’)\]]*\s+(?=[\"'“‘(\[]*[A-Z0-9*•-])|\n+"
)
_ABBREVIATION = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|No|Inc|Ltd|Co|Jr|Sr|U\.S|U\.K|e\.g|i\.e|a\.m|p\.m|[A-Z])\.$"
)
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*$")
_STOP = frozenset(
    "a an the and or but if then than that this these those there here it its is are was were be been being am "
    "of in on at to from for with without by as into onto over under about after before between during through "
    "i you he she we they me him her us them my your his our their mine yours ours theirs who whom whose which what "
    "when where why how do does did done doing have has had having can could will would shall should may might must "
    "not no nor so too very just also only own same such both each few more most other some any all "
    "s t re ve ll d m pm a.m p.m yes ok okay please sure certainly hello hi thanks thank".split()
)
_NEGATION = frozenset(
    "not no never none neither nor without cannot can't don't doesn't didn't isn't aren't wasn't weren't won't "
    "wouldn't shouldn't couldn't hasn't haven't hadn't lack lacks lacking unable".split()
)
_ABSENCE = re.compile(
    r"\b(?:unable to (?:answer|determine)|(?:not|n't|no) (?:\w+ ){0,3}(?:mention|provide|specif|contain|stat|information|clear|given|include)\w*)",
    re.IGNORECASE,
)
_REFERENCE = re.compile(
    r"\b(?:passages?|provided|given|according to|based on|context|documents?|text|article|sources?)\b", re.IGNORECASE
)
_HEDGE = frozenset(
    "may might could likely probably possibly perhaps suggests suggest suggesting appears appear seems seem overall "
    "generally typically usually often important essential recommended".split()
)
_WORD_NUMBERS = {
    word: str(value)
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}

_MAX_SENTENCES = 5000

FEATURES = (
    "words", "position", "sentences",
    "missing", "missing_weight", "worst_missing", "missing_count",
    "best_window", "best_two", "pairs_missing", "pairs_near_missing",
    "numbers", "numbers_missing", "numbers_missing_share",
    "names", "names_missing", "names_missing_share",
    "negation", "negation_gap", "absence", "reference", "hedges",
    "question_overlap", "source_words", "answer_missing", "answer_missing_max",
    "number_context", "name_context", "best_sentence", "negation_flip", "number_conflict",
)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return the start and end of every sentence or list item."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        part = text[start : match.start()]
        if "\n" not in match.group() and (_ABBREVIATION.search(part) or _LIST_MARK.match(part)):
            continue
        spans.append((start, match.end()))
        start = match.end()
    spans.append((start, len(text)))
    result = []
    for a, b in spans:
        part = text[a:b]
        stripped = part.strip()
        if _WORD.search(stripped):
            a += len(part) - len(part.lstrip())
            result.append((a, a + len(stripped)))
    return result


def stem(word: str) -> str:
    """Remove common endings, so that "opened" matches "opening"."""
    word = word.lower().replace("’", "'")
    if word.endswith("'s"):
        word = word[:-2]
    word = _WORD_NUMBERS.get(word, word)
    if word[0].isdigit():
        return word.replace(",", "").rstrip(".:")
    for ending in ("ational", "ization", "ations", "ation", "ingly", "edly", "ments", "ment", "ness", "ings", "ing",
                   "ies", "ied", "ers", "est", "ed", "es", "er", "ly", "al", "s", "e", "y"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]
    return word


# Words are compared by their stems, so the common ones need theirs too.
_STOP = _STOP | {stem(word) for word in _STOP}


def readable(text: str) -> str:
    """Turn JSON, such as a database record, into lines of plain text.

    Fields without a value are left out, so that an answer which mentions
    them is not covered.
    """
    if not text.lstrip().startswith(("{", "[")):
        return text
    try:
        data = json.loads(text)
    except ValueError:
        return text
    lines: list[str] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{path} {key}".strip())
        elif isinstance(value, list):
            for inner in value:
                walk(inner, path)
        elif value is False or (isinstance(value, str) and value.lower() in ("no", "none", "false")):
            lines.append(f"no {path}, not available.")
        elif value is True:
            lines.append(f"{path}: yes.")
        elif value is not None and value != "":
            lines.append(f"{path}: {value}.")

    walk(data, "")
    return "\n".join(lines)


@dataclass
class Sources:
    """The words of the sources, prepared for many lookups."""

    words: list[str]
    positions: dict[str, list[int]] = field(default_factory=dict)
    windows: list[set[str]] = field(default_factory=list)
    negated: list[bool] = field(default_factory=list)
    #: Content words, numbers and negation of every sentence.
    sentences: list[tuple[set[str], set[str], bool]] = field(default_factory=list)

    @classmethod
    def join(cls, texts: list[str], limit: int) -> Sources:
        """Prepare several texts as one, cut to a total length."""
        return cls.build("\n\n".join(readable(text) for text in texts)[:limit])

    @classmethod
    def build(cls, text: str) -> Sources:
        text = readable(text)
        # Make field names such as "OutdoorSeating" readable.
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
        raw = [m.group() for m in _WORD.finditer(text)]
        words = [stem(w) for w in raw]
        positions: dict[str, list[int]] = {}
        for i, word in enumerate(words):
            positions.setdefault(word, []).append(i)
        windows, negated = [], []
        for i in range(0, max(len(words) - 15, 1), 12):
            windows.append({w for w in words[i : i + 30] if w not in _STOP})
            negated.append(any(w.lower().replace("’", "'") in _NEGATION for w in raw[i : i + 30]))
        sentences = []
        # Repeated sentences add nothing but time.
        for text_part in dict.fromkeys(text[a:b] for a, b in split_sentences(text)[:_MAX_SENTENCES]):
            tokens = _WORD.findall(text_part)
            stems = {stem(w) for w in tokens} - _STOP
            sentences.append((stems, {w for w in stems if w[0].isdigit()}, is_negated(tokens)))
        return cls(words, positions, windows, negated, sentences)


def is_negated(tokens: list[str]) -> bool:
    lower = [w.lower().replace("’", "'") for w in tokens]
    # "Not only" affirms, and two negations cancel out.
    count = sum(w in _NEGATION for w in lower) - sum(
        a == "not" and b in ("only", "just") for a, b in zip(lower, lower[1:], strict=False)
    )
    return count % 2 == 1


def _numbers(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t[0].isdigit()]


def _in_sources(number: str, sources: Sources) -> bool:
    if number in sources.positions:
        return True
    # 21:00 may be written 21:0, 9 pm 21:00, and 2.0 as 2.
    parts = number.split(":")
    if len(parts) == 2 and parts[0].isdecimal() and parts[1].isdecimal():
        hour = int(parts[0])
        options = {f"{h}:{m}" for h in (hour, hour + 12) for m in (parts[1], parts[1].lstrip("0") or "0")}
        return any(o in sources.positions for o in options) or (int(parts[1]) == 0 and str(hour) in sources.positions)
    if number.isdecimal() and int(number) <= 12:
        return any(f"{h}:{m}" in sources.positions for h in (int(number), int(number) + 12) for m in ("0", "00"))
    if re.fullmatch(r"\d+\.0+", number):
        return number.split(".")[0] in sources.positions
    return f"{number}.0" in sources.positions


def _names(sentence: str) -> list[str]:
    """Return capitalized words, except the one that starts the sentence."""
    found = []
    for m in re.finditer(r"[A-Z][^\W\d_]+", sentence):
        before = sentence[: m.start()].rstrip()
        if not before or before[-1] in ".!?:\"“*•-(" or re.fullmatch(r"\d+[.)]", before):
            continue
        found.append(stem(m.group()))
    return [name for name in found if name not in _STOP]


def _distance(a: str, others: set[str], sources: Sources) -> float:
    """How close a word of the sentence is to its other words in the sources."""
    places = sources.positions.get(a, ())
    best = 0.0
    for place in places[:50]:
        near = set(sources.words[max(place - 12, 0) : place + 13])
        best = max(best, len(others & near) / max(len(others), 1))
    return best


def sentence_features(
    answer: str, sources: Sources, question: str = ""
) -> tuple[list[tuple[int, int]], np.ndarray, list[dict[str, list[str]]]]:
    """Return the sentences, their features, and what is missing in the sources."""
    spans = split_sentences(answer)
    asked = {stem(w) for w in _WORD.findall(question)} - _STOP
    total = max(len(sources.words), 1)
    rows: list[list[float]] = []
    missing_parts: list[dict[str, list[str]]] = []
    for index, (start, end) in enumerate(spans):
        sentence = answer[start:end]
        raw = _WORD.findall(sentence)
        stems = [stem(w) for w in raw]
        content = [w for w in stems if w not in _STOP]
        unique = set(content)
        lower = {w.lower().replace("’", "'") for w in raw}
        weights = {
            # Long and rare words say more than short, frequent ones.
            w: math.log(1 + total / (1 + len(sources.positions.get(w, ())))) * min(len(w), 8) / 8
            for w in unique
        }
        number_list = _numbers(stems)
        numbers_missing = [n for n in number_list if not _in_sources(n, sources)]
        missing = [w for w in unique if w not in sources.positions and (not w[0].isdigit() or w in numbers_missing)]
        names = _names(sentence)
        names_missing = [n for n in names if n not in sources.positions]
        covered = [len(unique & window) / max(len(unique), 1) for window in sources.windows]
        best = int(np.argmax(covered)) if covered else 0
        rest = unique - (sources.windows[best] if covered else set())
        second = max((len(rest & w) for w in sources.windows), default=0) / max(len(unique), 1)
        pairs = list(zip(content, content[1:], strict=False))
        pairs_missing = near_missing = 0
        for a, b in pairs:
            places = sources.positions.get(a, ())
            following = sources.positions.get(b, ())
            gaps = [abs(q - p) for p in places[:40] for q in following[:40]]
            nearest = min(gaps, default=999)
            pairs_missing += nearest > 3
            near_missing += nearest > 15
        negated = bool(lower & _NEGATION)
        best_cover, flipped, conflict = 0.0, 0.0, 0.0
        plain = {w for w in unique if not w[0].isdigit()}
        for stems_there, numbers_there, negated_there in sources.sentences:
            cover = len(plain & stems_there) / max(len(plain), 1)
            if cover > best_cover:
                best_cover = cover
                flipped = cover if is_negated(raw) != negated_there else 0.0
                # The same statement with another number
                conflict = cover if numbers_missing and numbers_there else 0.0
        others = plain
        n = max(len(unique), 1)
        rows.append([
            len(raw), index / max(len(spans) - 1, 1), len(spans),
            len(missing) / n,
            sum(weights[w] for w in missing) / max(sum(weights.values()), 1e-9),
            max((weights[w] for w in missing), default=0.0), len(missing),
            covered[best] if covered else 0.0, (covered[best] + second) if covered else 0.0,
            pairs_missing / max(len(pairs), 1), near_missing / max(len(pairs), 1),
            len(number_list), len(numbers_missing), len(numbers_missing) / max(len(number_list), 1),
            len(names), len(names_missing), len(names_missing) / max(len(names), 1),
            negated, negated and not (covered and sources.negated[best]),
            bool(_ABSENCE.search(sentence)), bool(_REFERENCE.search(sentence)), len(lower & _HEDGE),
            len(unique & asked) / n, math.log(total), 0.0, 0.0,
            min((_distance(x, others, sources) for x in number_list if x in sources.positions), default=1.0),
            min((_distance(x, others - {x}, sources) for x in set(names) if x in sources.positions), default=1.0),
            best_cover, flipped, conflict,
        ])
        by_stem = dict(zip(stems, raw, strict=True))
        missing_parts.append({
            "numbers": list(dict.fromkeys(by_stem[x] for x in numbers_missing)),
            "names": list(dict.fromkeys(by_stem.get(x, x) for x in names_missing)),
            "words": sorted((by_stem[x] for x in missing if x not in names_missing and not x[0].isdigit()), key=len, reverse=True),
        })
    matrix = np.asarray(rows, dtype=np.float64).reshape(-1, len(FEATURES))
    if len(matrix):
        column = FEATURES.index("answer_missing")
        share = matrix[:, FEATURES.index("missing_weight")]
        matrix[:, column] = share.mean()
        matrix[:, column + 1] = share.max()
    return spans, matrix, missing_parts

