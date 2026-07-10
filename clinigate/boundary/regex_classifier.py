"""Deterministic regex + checksum PII classifier (no model, no network).

Pattern-list layout follows aegis-crew's guardrail spine; the clinic-relevant
patterns (PT phone/NIF/SNS/CC/IBAN/postal) are authored here. Where an
official check digit exists (NIF, Cartão de Cidadão, IBAN, credit-card Luhn)
the match is only reported if the checksum passes — deterministic validation,
far fewer false positives than regex alone.

Honest limits, by design:
- Person NAMES need NER — that's the Presidio plug-in's job, not regex.
- NIFs in the 9x range are excluded: a 9-digit number starting with 9 is
  indistinguishable from a PT mobile number without context, and the NIF
  checksum alone passes ~1 in 11 phone numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from clinigate.boundary.classifier import Finding, resolve_overlaps


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def luhn_valid(text: str) -> bool:
    """Standard Luhn over the digits of `text` (credit cards)."""
    digits = [int(c) for c in _digits(text)]
    if len(digits) < 13:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def nif_valid(text: str) -> bool:
    """PT NIF mod-11 check digit (9 digits)."""
    digits = _digits(text)
    if len(digits) != 9:
        return False
    total = sum(int(d) * (9 - i) for i, d in enumerate(digits[:8]))
    check = 11 - (total % 11)
    if check >= 10:
        check = 0
    return check == int(digits[8])


def iban_valid(text: str) -> bool:
    """ISO 13616 mod-97 check over the full IBAN."""
    iban = re.sub(r"\s", "", text).upper()
    if not (15 <= len(iban) <= 34) or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def cc_cidadao_valid(text: str) -> bool:
    """Cartão de Cidadão check digit: Luhn over base-36 char values,
    rightmost char is the check position (official IRN algorithm)."""
    doc = re.sub(r"\s", "", text).upper()
    if not re.fullmatch(r"\d{9}[A-Z]{2}\d", doc):
        return False
    total = 0
    second = False
    for c in reversed(doc):
        value = int(c, 36)
        if second:
            value *= 2
            if value > 9:
                value -= 9
        total += value
        second = not second
    return total % 10 == 0


@dataclass(frozen=True)
class PatternSpec:
    label: str
    pattern: re.Pattern
    validator: Optional[Callable[[str], bool]] = None
    group: int = 0  # report this capture group (0 = whole match)


_PATTERNS: list[PatternSpec] = [
    PatternSpec(
        "EMAIL",
        re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"),
    ),
    PatternSpec(
        "IBAN",
        re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}(?![A-Za-z0-9])"),
        validator=iban_valid,
    ),
    PatternSpec(
        "CREDIT_CARD",
        # Trailing "." only blocks when a digit follows (a real decimal) —
        # a sentence-ending period after the card must not mask the match.
        re.compile(r"(?<![\d.])\d(?:[ \-]?\d){12,18}(?!\d)(?!\.\d)"),
        validator=luhn_valid,
    ),
    PatternSpec(
        "CC_CIDADAO",
        re.compile(r"(?<![A-Za-z0-9])\d{8}[ ]?\d[ ]?[A-Z]{2}\d(?![A-Za-z0-9])"),
        validator=cc_cidadao_valid,
    ),
    PatternSpec(
        # Contiguous or the official 3-3-3 grouping ("123 456 789") — invoices
        # print NIFs spaced; the checksum validator strips separators anyway.
        # First digit 1-8: covers individuals (1-3), non-residents (45),
        # companies (5), public bodies (6), herança indivisa etc. (7x) and
        # sole traders (8). Only the 9x range is excluded (phone collision).
        "NIF",
        re.compile(r"(?<!\d)[1-8]\d{2}[ .]?\d{3}[ .]?\d{3}(?!\d)"),
        validator=nif_valid,
    ),
    PatternSpec(
        # +351 or the 00351 dialing form, or bare national format.
        "PHONE_PT",
        re.compile(r"(?<![\d+])(?:(?:\+|00)351[ .\-]?)?(?:2\d|9[1236])\d[ .\-]?\d{3}[ .\-]?\d{3}(?!\d)"),
    ),
    PatternSpec(
        # Número de utente do SNS: 9 digits (contiguous or 3-3-3 spaced) with
        # no public checksum, so it is only reported in context ("SNS"/
        # "utente" within a few chars).
        "SNS_UTENTE",
        re.compile(r"(?i)(?:sns|utente)\D{0,12}(\d{3}[ .]?\d{3}[ .]?\d{3})(?!\d)"),
        group=1,
    ),
    PatternSpec(
        "POSTAL_CODE_PT",
        re.compile(r"(?<![\d\-])\d{4}-\d{3}(?![\d\-])"),
    ),
    PatternSpec(
        # Dates alone are too false-positive-prone; only flag them when a
        # birth-date cue precedes ("DOB", "born", "data de nascimento", ...).
        "DATE_OF_BIRTH",
        re.compile(
            r"(?i)(?:dob|date of birth|born(?: on)?|data de nascimento|nascimento|nascid[oa](?: em| a)?)"
            r"\W{0,5}(\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4})"
        ),
        group=1,
    ),
]


class RegexClassifier:
    """Deterministic plug-in: regex candidates, checksum-gated where possible."""

    name = "regex"

    def __init__(self, patterns: list[PatternSpec] | None = None):
        self._patterns = patterns if patterns is not None else _PATTERNS

    def classify(self, text: str) -> list[Finding]:
        findings: list[Finding] = []
        for spec in self._patterns:
            for match in spec.pattern.finditer(text):
                candidate = match.group(spec.group)
                if spec.validator is not None and not spec.validator(candidate):
                    continue
                start, end = match.span(spec.group)
                findings.append(Finding(
                    label=spec.label, start=start, end=end, text=candidate,
                    classifier=self.name, validated=spec.validator is not None,
                ))
        return resolve_overlaps(findings, text)
