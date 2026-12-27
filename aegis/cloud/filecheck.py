"""
Find likely mistakes in a data file, and derive rules from its good rows.

Nothing has to be configured. Two ideas do most of the work: a value should
look like the rest of its column, and columns that belong together, such as a
postcode and its city, should agree in every row.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np

from aegis.cloud.monitors import _EMAIL
from aegis.cloud.profiles import MIN_ROWS, build_profile, is_missing, is_number
from aegis.core.exceptions import ValidationError

Row = dict[str, Any]
#: A column has a type when at least this share of its values fits it.
_TYPICAL = 0.9
#: Empty cells are listed one by one up to this share of a column.
_FEW_EMPTY = 0.02
_MAX_LISTED = 500
#: Distance from the middle, in interquartile ranges, that is suspicious.
_FENCE = 4.0
#: Names of people and places are full of similar, correct spellings.
_PROPER_NAME = re.compile(r"name|city|town|street|address|author|person", re.IGNORECASE)
#: Every person's name may be spelled in its own way.
_PERSON = re.compile(r"(sur|last|first|family|given|middle|full|customer|person)[ _-]?name", re.IGNORECASE)
#: Columns compared with each other, and the largest file for which it is done.
_MAX_PAIRED_COLUMNS = 40

_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d{1,3})?")
_GROUPED = re.compile(r"[+-]?\d{1,3}(,\d{2,3})+(\.\d+)?")
_WITH_UNIT = re.compile(r"[+-]?(?:\d[\d,]*\.?\d*|\.\d+)\s*([^\W\d_][^\d]{0,9}|%)")
_EMPTY_WORDS = {
    "n/a", "na", "n.a.", "nan", "null", "none", "nil", "-", "--", "?", "unknown",
    "undefined", "empty", "#n/a", "missing", "not available",
}
_SURELY_EMPTY = {"n/a", "#n/a", "nan", "null", "empty", "?"}
_CODE_NAME = re.compile(
    r"(^|[^a-z])((id|zip|pin|code|phone|mobile|postal|postcode|sku|isbn|issn)([^a-z]|$)"
    # "Agency number" is a code, but "number of cars" is an amount.
    r"|(no|nr|num|number)([^a-z]*$))",
    re.IGNORECASE,
)
#: Names of columns in which a repeated value is suspicious.
_KEY_NAME = re.compile(r"(^|[^a-z])(id|sku|no|nr|uuid)([^a-z]|$)", re.IGNORECASE)
_SPREADSHEET_DATE = re.compile(
    r"\d{1,2}-(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)-\d{2}",
    re.IGNORECASE,
)


def _as_number(value: Any) -> float | None:
    if is_number(value):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if _GROUPED.fullmatch(text):
            text = text.replace(",", "")
        if _NUMBER.fullmatch(text):
            number = float(text)
            return number if is_number(number) else None
    return None


def _is_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not re.match(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        datetime.fromisoformat(re.sub(r"[zZ]$", "+00:00", value))
    except ValueError:
        return False
    return True


_KINDS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "number": (lambda v: _as_number(v) is not None, "is not a number"),
    "email": (
        lambda v: isinstance(v, str) and _EMAIL.fullmatch(v) is not None,
        "is not an email address",
    ),
    "datetime": (_is_datetime, "is not a valid date"),
}


def _blank(value: Any) -> bool:
    return is_missing(value) or (isinstance(value, str) and not value.strip())


def _quote(value: Any) -> str:
    text = str(value)
    return f"“{text[:57]}…”" if len(text) > 58 else f"“{text}”"


def _shape(value: str) -> str:
    """Return the form of a text: "MH-12 AB" and "KA-05 XY" are both "a-9 a"."""
    text = re.sub(r"\d+(st|nd|rd|th)\b", "a", value.strip(), flags=re.IGNORECASE)
    text = re.sub(r"[^\W\d_]+", "a", text)
    text = re.sub(r"\d{1,3}(,\d{3})+|\d+", "9", text)
    return re.sub(r"a(\s+a)+", "a", re.sub(r"\s+", " ", text))


def _outliers(values: list[tuple[int, float]]) -> set[int]:
    """Return the rows whose number is far from all the others."""
    data = np.array([number for _, number in values])
    if len(data) < MIN_ROWS:
        return set()

    def far(x: np.ndarray) -> np.ndarray:
        low, middle, high = np.quantile(x, [0.25, 0.5, 0.75])
        spread = high - low
        return np.abs(x - middle) > _FENCE * spread if spread > 0 else np.zeros(len(x), bool)

    suspicious = far(data)
    positive = data > 0
    if positive.mean() > _TYPICAL:
        # Amounts are often skewed; judge those on a logarithmic scale too.
        on_log_scale = np.ones(len(data), bool)
        on_log_scale[positive] = far(np.log(data[positive]))
        suspicious &= on_log_scale
    if suspicious.mean() > 0.02:
        return set()  # So common that it is normal here
    return {row for (row, _), bad in zip(values, suspicious, strict=True) if bad}


def _one_slip_apart(a: str, b: str) -> bool:
    """Return whether one wrong, missing, extra or swapped letter separates two texts."""
    if len(a) > len(b):
        a, b = b, a
    start = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))
    if len(a) == len(b):
        rest_a, rest_b = a[start:], b[start:]
        swapped = rest_a[:2] == rest_b[:2][::-1] and rest_a[2:] == rest_b[2:]
        return rest_a[1:] == rest_b[1:] or swapped
    return len(b) - len(a) == 1 and a[start:] == b[start + 1 :]


def _misspellings(counts: Counter[str]) -> dict[str, str]:
    """Map rare values to a frequent value that differs by one slip."""

    def variants(text: str) -> set[str]:
        """The text, and the text without any one of its letters."""
        return {text, *(text[:i] + text[i + 1 :] for i in range(len(text)))}

    total = sum(counts.values())
    frequent: dict[str, list[str]] = defaultdict(list)
    budget = 200_000  # Letters, so that long texts do not use up the memory
    for value, n in counts.most_common(1000):
        budget -= len(value) ** 2
        if n < 5 or budget < 0:
            break
        for variant in variants(value) if len(value) >= 4 else ():
            frequent[variant].append(value)
    result: dict[str, str] = {}
    if not frequent:
        return result
    for value, n in counts.items():
        if not 3 <= len(value) <= 400:
            continue
        for match in {m for variant in variants(value) for m in frequent.get(variant, ())}:
            if match == value or n > max(2, 0.02 * counts[match]) or counts[match] < 10 * n:
                continue
            # "Unit 1" and "Unit 2" differ on purpose, unless nearly every
            # row says "Unit 1".
            only_digits = re.sub(r"\d", "", match) == re.sub(r"\d", "", value)
            if only_digits and counts[match] < 0.5 * total:
                continue
            if _one_slip_apart(value, match):
                result[value] = match
                break
    return result


def _misspelled_words(texts: list[tuple[int, str]]) -> dict[int, tuple[str, str]]:
    """Find words that occur once and are one slip from a very common word."""
    words = [(i, re.findall(r"[^\W\d_]{6,}", value)) for i, value in texts]
    counts = Counter(word for _, found in words for word in set(found))
    typos = {
        word: match
        for word, match in _misspellings(counts).items()
        if counts[word] == 1
        and counts[match] >= 20
        # Singular and plural are both correct.
        and word.rstrip("s") != match.rstrip("s")
    }
    return {
        i: (word, typos[word]) for i, found in words for word in found if word in typos
    }


def _disagreements(
    rows: list[Row], names: list[str], amounts: set[str]
) -> dict[tuple[int, str], tuple[str, str]]:
    """Find cells that contradict what the rest of the file says.

    When rows with the same value in one column nearly always share the value
    of another column, the few exceptions are suspicious. Amounts and counts
    are free to vary, so they decide nothing and need stronger evidence.

    Returns:
        For each suspicious (row, column): the deciding column, and the value
        that similar rows have.
    """
    n = len(rows)
    codes: dict[str, np.ndarray] = {}
    values: dict[str, np.ndarray] = {}
    for name in names[:_MAX_PAIRED_COLUMNS]:
        column = np.array(
            ["" if _blank(row.get(name)) else str(row[name]).strip() for row in rows]
        )
        distinct, code = np.unique(column, return_inverse=True)
        if distinct[0] == "":
            code = code - 1  # Empty cells get -1 and take no part
            distinct = distinct[1:]
        if len(distinct) >= 2:
            codes[name], values[name] = code, distinct

    found: dict[tuple[int, str], tuple[str, str]] = {}
    strength: dict[tuple[int, str], float] = {}
    for key, key_code in codes.items():
        if len(values[key]) > n / 3 or key in amounts:
            continue  # Too few repetitions to learn from
        for other, other_code in codes.items():
            if other == key:
                continue
            both = np.flatnonzero((key_code >= 0) & (other_code >= 0))
            if len(both) < MIN_ROWS:
                continue
            width = len(values[other])
            pair, pair_count = np.unique(
                key_code[both].astype(np.int64) * width + other_code[both],
                return_counts=True,
            )
            group = pair // width
            size = np.bincount(group, pair_count, minlength=len(values[key]))
            top = np.zeros(len(values[key]))
            np.maximum.at(top, group, pair_count)
            large = size >= 4
            if size[large].sum() < 0.5 * len(both):
                continue
            agree = top[large].sum() / size[large].sum()
            usual = np.bincount(other_code[both]).max() / len(both)
            # The key must explain the column, and not perfectly.
            least = 0.97 if other in amounts else 0.85
            if not least <= agree < 1 or 1 - agree > 0.3 * (1 - usual):
                continue
            winner = np.full(len(values[key]), -1)
            is_top = pair_count == top[group]
            winner[group[is_top]] = pair[is_top] % width
            share = np.divide(top, size, out=np.zeros_like(top), where=size > 0)
            k, o = key_code[both], other_code[both]
            # A value that such rows have again and again is a real alternative.
            seldom = pair_count <= np.maximum(2, 0.1 * size[group])
            position = np.searchsorted(pair, k.astype(np.int64) * width + o)
            wrong = both[
                (o != winner[k]) & large[k] & (share[k] >= 0.7) & seldom[position]
            ]
            for i in wrong.tolist():
                cell, confidence = (i, other), float(share[key_code[i]])
                if confidence > strength.get(cell, 0.0):
                    strength[cell] = confidence
                    found[cell] = (key, str(values[other][winner[key_code[i]]]))
    return found


def check_file(rows: list[Row]) -> dict[str, Any]:
    """Return the problems of a file, and rules that its good rows follow."""
    if len(rows) < 2:
        raise ValidationError("The file needs at least two rows.")
    names = list(dict.fromkeys(name for row in rows for name in row))
    if not names or len(names) > 200:
        raise ValidationError("The file must have 1 to 200 columns.")

    problems: dict[tuple[int, str | None], str] = {}
    amounts: set[str] = set()
    columns: list[dict[str, Any]] = []
    rules: dict[str, dict[str, Any]] = {}

    def report(row: int, column: str | None, message: str) -> None:
        # The first, most specific finding about a cell is the one to show.
        problems.setdefault((row, column), message)

    first: dict[str, int] = {}
    copies: set[int] = set()
    for i, row in enumerate(rows):
        key = json.dumps(row, sort_keys=True, default=str)
        if key in first:
            copies.add(i)
            report(i, None, f"is a copy of row {first[key] + 1}")
        first.setdefault(key, i)

    for name in names:
        everything = [(i, row.get(name)) for i, row in enumerate(rows)]
        filled = [(i, value) for i, value in everything if not _blank(value)]
        if any(isinstance(value, (dict, list)) for _, value in filled):
            raise ValidationError(f"Column '{name}' must hold plain values.")
        words = {
            i for i, v in filled
            if isinstance(v, str) and v.strip().lower() in _EMPTY_WORDS
        }
        # "Unknown" can be a title or an answer. Trust it only when it repeats
        # in a column of many different values, unlike "N/A" and the like.
        often = len(words) >= 3 and len({str(v) for _, v in filled}) > 10
        if not often:
            words = {i for i in words if str(rows[i][name]).strip().lower() in _SURELY_EMPTY}
        if len(words) == len(filled):
            words = set()  # The whole column is unused, which is no mistake
        if len(words) > max(3, _FEW_EMPTY * len(rows)):
            # A habit of the whole file, not a mistake in single rows
            i = min(words)
            report(i, name, f"says {_quote(rows[i][name])} instead of being empty, in {len(words)} rows")
        else:
            for i in words:
                report(i, name, f"says {_quote(rows[i][name])} instead of being empty")
        present = [(i, value) for i, value in filled if i not in words]
        missing = len(rows) - len(filled)
        counts = Counter(str(value).strip() for _, value in present)
        plain_name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
        is_code = _CODE_NAME.search(plain_name) is not None

        kind = next(
            (
                key
                for key, (fits, _) in _KINDS.items()
                if present and sum(fits(v) for _, v in present) >= _TYPICAL * len(present)
            ),
            "text",
        )
        columns.append(
            {"name": name, "type": kind, "missing": missing, "distinct": len(counts)}
        )
        if not present:
            continue
        required = missing <= (1 - _TYPICAL) * len(rows)
        if 0 < missing <= _FEW_EMPTY * len(rows):
            for i, value in everything:
                if _blank(value):
                    report(i, name, "is empty")

        texts = [(i, v) for i, v in present if isinstance(v, str)]
        for i, value in texts:
            if "\ufffd" in value or re.search(r"[ÃÂ][\u0080-\u00bf]", value):
                report(i, name, "has unreadable characters")

        turned = [i for i, v in texts if _SPREADSHEET_DATE.fullmatch(v.strip())]
        if len(turned) <= 0.2 * len(present):
            for i in turned:
                report(
                    i, name,
                    f"was probably turned into a date by a spreadsheet: {_quote(rows[i][name])}",
                )

        rule: dict[str, Any] | None = {"type": "string", "required": required}
        units = _unit_problems(texts, len(present))
        for i, message in units.items():
            report(i, name, message)

        if kind != "text":
            fits, message = _KINDS[kind]
            for i, value in present:
                if not fits(value):
                    report(i, name, f"{message}: {_quote(value)}")
        if kind == "number":
            numbers = [(i, n) for i, v in present if (n := _as_number(v)) is not None]
            grouped = {i for i, v in texts if _GROUPED.fullmatch(v.strip())}
            if 0 < len(grouped) < len(numbers):
                for i in grouped:
                    report(i, name, f"has a thousands separator: {_quote(rows[i][name])}")
            negative = {i for i, n in numbers if n < 0}
            if len(negative) > 0.02 * len(numbers):
                negative = set()
            else:
                rule["min"] = 0
            for i in negative:
                report(i, name, "is negative, unlike the rest")
            if not is_code:
                amounts.add(name)
                for i in _outliers(numbers) - negative:
                    report(i, name, f"is far from all other values: {_quote(rows[i][name])}")
            usual, n_usual = Counter(n for _, n in numbers).most_common(1)[0]
            # Mostly zero is normal for amounts; mostly 2024 is a constant.
            if usual != 0 and n_usual >= 0.7 * len(numbers):
                rare = Counter(n for _, n in numbers)
                others = [n for n, count in rare.items() if count <= max(2, 0.002 * len(numbers))]
                if len(others) >= 3 and sum(rare[n] for n in others) >= 0.5 * (len(numbers) - n_usual):
                    for i, n in numbers:
                        if n in others:
                            report(i, name, f"is {_quote(rows[i][name])}, but nearly every row says {_quote(f'{usual:g}')}")
            rule["type"] = "number"
        elif kind == "datetime":
            rule["type"] = "datetime"
        elif kind == "email":
            rule["format"] = "email"
        else:
            is_person = _PERSON.search(plain_name) is not None
            for i, message in ({} if is_person else _shape_problems(texts)).items():
                report(i, name, message)
            typos = {} if is_person else _misspellings(counts)
            for i, value in present:
                if (match := typos.get(str(value).strip())) is not None:
                    report(i, name, f"{_quote(value)} may be a typing error for {_quote(match)}")
            if not _PROPER_NAME.search(name):
                for i, (word, match) in _misspelled_words(texts).items():
                    report(i, name, f"has {_quote(word)}, which may be a typing error for {_quote(match)}")
            if len(counts) - len(typos) <= 50 and len(present) >= 10 * len(counts):
                usual_words = {str(rows[i][name]).strip() for i in words}
                rule["allowed"] = sorted((set(counts) - set(typos)) | usual_words)
            if all(isinstance(v, bool) for _, v in present):
                rule = {"type": "boolean", "required": required}
            elif len(texts) < len(present):
                rule = None  # Mixed values: no rule fits
        if rule is not None:
            rules[name] = rule

        repeated = len(present) - len(counts)
        looks_like_key = kind == "email" or _KEY_NAME.search(plain_name) is not None
        if looks_like_key and 0 < repeated <= 0.01 * len(present) and len(present) >= MIN_ROWS:
            seen: set[str] = set()
            for i, value in present:
                if str(value).strip() in seen and i not in copies:
                    report(i, name, f"repeats an earlier value: {_quote(value)}")
                seen.add(str(value).strip())

    for (i, name), (key, expected) in _disagreements(rows, names, amounts).items():
        report(
            i,
            name,
            f"is {_quote(rows[i][name])}, but rows with the same {key} "
            f"say {_quote(expected)}",
        )

    listed = [
        {"row": row + 1, "column": column, "message": message}
        for (row, column), message in problems.items()
    ]
    listed.sort(key=lambda item: item["row"])
    by_column: dict[str, int] = defaultdict(int)
    for item in listed:
        if item["column"] is not None:
            by_column[item["column"]] += 1
    for column in columns:
        column["problems"] = by_column[column["name"]]
    return {
        "rows": len(rows),
        "rows_with_problems": len({item["row"] for item in listed}),
        "columns": columns,
        "problem_count": len(listed),
        "problems": listed[:_MAX_LISTED],
        "rules": rules,
        "_bad_rows": {row for row, _ in problems},
    }


def _unit_problems(texts: list[tuple[int, str]], total: int) -> dict[int, str]:
    """Find numbers whose unit is written differently from the rest."""
    units: dict[int, str] = {}
    for i, value in texts:
        match = _WITH_UNIT.fullmatch(value.strip())
        if match:
            units[i] = match.group(1).strip()
    plain = total - len(units)
    kinds = Counter(units.values())
    if not kinds or len(kinds) > 10 or len(units) < 3:
        return {}
    others = sum(1 for i, v in texts if i not in units and _as_number(v) is None)
    if others > (1 - _TYPICAL) * total:
        return {}  # Not a column of quantities
    usual, n_usual = kinds.most_common(1)[0]
    if plain - others >= n_usual:
        return {i: f"has a unit, unlike the rest: “{u}”" for i, u in units.items()}
    return {
        i: f"uses the unit “{u}”; most rows use “{usual}”"
        for i, u in units.items()
        if u != usual
    }


def _shape_problems(texts: list[tuple[int, str]]) -> dict[int, str]:
    """Find values written in another form than the rest of the column."""
    if len(texts) < MIN_ROWS:
        return {}
    shapes = {i: _shape(value) for i, value in texts}
    counts = Counter(shapes.values())
    same = Counter(value for _, value in texts)
    usual, n_usual = counts.most_common(1)[0]
    share = n_usual / len(texts)
    # Codes, dates and times follow a fixed form; ordinary words vary.
    fixed_form = "9" in usual and len(counts) <= 12
    if share < (0.6 if fixed_form else 0.95):
        return {}
    example = next(value for i, value in texts if shapes[i] == usual)
    return {
        i: f"is written differently from the rest: {_quote(value)}, not like {_quote(example)}"
        for i, value in texts
        if shapes[i] != usual
        and counts[shapes[i]] <= 0.25 * len(texts)
        # A value that many rows share is an answer, not a slip.
        and same[value] <= max(3, 0.02 * len(texts))
    }


def monitor_config(rows: list[Row]) -> dict[str, Any]:
    """Build a records monitor from the good rows of a file."""
    result = check_file(rows)
    numbers = {c["name"] for c in result["columns"] if c["type"] == "number"}
    good = [
        {
            name: None
            if _blank(value)
            else _as_number(value)
            if name in numbers
            else value
            for name, value in row.items()
        }
        for i, row in enumerate(rows)
        if i not in result["_bad_rows"]
    ]
    return {
        "rules": result["rules"],
        "allow_unknown_fields": True,
        "profile": build_profile(good) if len(good) >= MIN_ROWS else None,
    }
