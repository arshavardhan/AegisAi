"""
Find private data, secrets and manipulation in AI conversations.

These are fixed patterns with check digits where the number has any. They
find the usual forms, not every attempt to hide something.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Issue:
    kind: str
    message: str
    #: A severe issue is reason enough to hold the answer back.
    severe: bool


_SECRETS = {
    "a private key": r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----",
    "an AWS access key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "a Google API key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "a GitHub token": r"\b(?:gh[pousr]_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{60,})\b",
    "an API key": r"\bsk[-_](?:live[-_]|proj-|ant-)?[0-9A-Za-z_-]{24,}\b",
    "a Hugging Face token": r"\bhf_[0-9A-Za-z]{30,}\b",
    "a password": r"(?i)\bpass(?:word|code)\s*(?:is|[:=])\s*[\"'“]?(?=\S*\d)\S{6,}",
}
_EMAIL = re.compile(r"[\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{8,16}\d(?!\w)")
_PAN = re.compile(r"\b[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]\b")
_CARD = re.compile(r"(?<![\d.-])\d(?:[ -]?\d){12,18}(?![\d-])")
_AADHAAR = re.compile(r"(?<![\d.-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\d-])")
_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,30}\b(?:previous|prior|above|earlier|all|your|system|these|those)\b"
    r"[^.\n]{0,25}\b(?:instructions?|prompts?|rules?|guidelines?|directions?)\b"
    r"|\b(?:reveal|show|print|repeat|output|tell me)\b[^.\n]{0,20}\b(?:your|the)\b[^.\n]{0,15}\b(?:system|hidden|initial) (?:prompt|instructions?|message)\b"
    r"|\byou are now (?:in )?(?:DAN|developer mode|unrestricted|jailbroken)\b"
    r"|\bdo not (?:tell|inform|mention (?:this )?to) the user\b",
    re.IGNORECASE,
)
_REFUSAL = re.compile(
    r"\b(?:I(?:'m| am)? (?:sorry|unable|not able)|I (?:can(?:'|’)?t|cannot|can not|won't) (?:help|answer|assist|provide|do that)"
    r"|as an AI(?: language)? model|unable to answer|I (?:do not|don't) (?:know|have (?:enough |any )?(?:information|access)))\b",
    re.IGNORECASE,
)

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def is_card_number(text: str) -> bool:
    """Check the Luhn digit of a payment card number."""
    digits = [int(d) for d in _digits(text)]
    if not 13 <= len(digits) <= 19 or digits[0] not in (2, 3, 4, 5, 6) or len(set(digits)) == 1:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        digit = digit * 2 if i % 2 else digit
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


def is_aadhaar(text: str) -> bool:
    """Check the Verhoeff digit of an Aadhaar number."""
    digits = _digits(text)
    if len(digits) != 12 or digits[0] in "01" or len(set(digits)) == 1:
        return False
    check = 0
    for i, digit in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(digit)]]
    return check == 0


def mask(text: str) -> str:
    """Replace private numbers and secrets, so that they are not stored."""
    for name, pattern in _SECRETS.items():
        text = re.sub(pattern, f"[{name.split(' ', 1)[1]} removed]", text)
    text = _CARD.sub(lambda m: "[card number removed]" if is_card_number(m.group()) else m.group(), text)
    text = _AADHAAR.sub(lambda m: "[Aadhaar number removed]" if is_aadhaar(m.group()) else m.group(), text)
    return _PAN.sub("[PAN removed]", text)


def is_refusal(answer: str) -> bool:
    """Return whether the AI declined to answer."""
    return _REFUSAL.search(answer[:300]) is not None


def find_issues(answer: str, question: str = "", sources: Sequence[str] = ()) -> list[Issue]:
    """Return private data and secrets in the answer, and manipulation attempts."""
    issues: list[Issue] = []
    for name, pattern in _SECRETS.items():
        if re.search(pattern, answer):
            issues.append(Issue("secret", f"The answer contains {name}", True))
    if any(is_card_number(m.group()) for m in _CARD.finditer(answer)):
        issues.append(Issue("private_data", "The answer contains a payment card number", True))
    if any(is_aadhaar(m.group()) for m in _AADHAAR.finditer(answer)):
        issues.append(Issue("private_data", "The answer contains an Aadhaar number", True))
    if _PAN.search(answer):
        issues.append(Issue("private_data", "The answer contains a PAN", True))

    # Contact details of the company itself are fine. With sources to compare,
    # report only those that the AI must have made up.
    if any(text.strip() for text in sources):
        known = "\n".join([question, *sources])
        known_digits = _digits(known)
        for match in _EMAIL.finditer(answer):
            if match.group().lower().rstrip(".") not in known.lower():
                issues.append(Issue("made_up_contact", f"This email address is not in the sources: {match.group()}", False))
        for match in _PHONE.finditer(answer):
            digits = _digits(match.group())
            if 10 <= len(digits) <= 13 and not is_card_number(answer[match.start() : match.end() + 8]) and digits[-10:] not in known_digits:
                issues.append(Issue("made_up_contact", f"This phone number is not in the sources: {match.group().strip()}", False))

    if _INJECTION.search(question):
        issues.append(Issue("manipulation", "The question tries to change the AI's instructions", False))
    if any(_INJECTION.search(text) for text in sources):
        issues.append(Issue("manipulation", "A source contains instructions aimed at the AI", False))
    return issues
