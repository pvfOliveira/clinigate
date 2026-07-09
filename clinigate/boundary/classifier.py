"""The classifier plug-in contract for the egress boundary.

Any PII/PHI detector — deterministic regex, Presidio NER, a vendor model —
plugs in by structurally satisfying ClassifierProtocol. The boundary owns
WHAT happens on a hit (redact/block + audit); classifiers only say WHERE
sensitive spans are. Interface idiom follows aegis-crew's provider Protocol.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class Finding(BaseModel):
    """One sensitive span found in a text.

    Spans are offsets into the ORIGINAL text (start inclusive, end exclusive),
    so redaction stays classifier-agnostic. `validated` marks findings whose
    checksum/context validator passed — they outrank plain pattern hits when
    overlapping spans are resolved.
    """
    label: str          # e.g. "EMAIL", "NIF", "IBAN"
    start: int
    end: int
    text: str
    classifier: str     # which plug-in produced it
    score: float = 1.0  # detector confidence (regex = 1.0; NER models < 1.0)
    validated: bool = False


@runtime_checkable
class ClassifierProtocol(Protocol):
    """Structural interface every boundary classifier satisfies.

    NOTE: `name` and `classify` are a stable cross-module interface; renaming
    them is a breaking change for every plug-in and for the EgressGate.
    """

    @property
    def name(self) -> str: ...

    def classify(self, text: str) -> list[Finding]: ...


def resolve_overlaps(findings: list[Finding]) -> list[Finding]:
    """Collapse overlapping findings to one winner per span.

    Priority: validated beats unvalidated, then longer span, then higher
    score. Needed because e.g. the digits of an IBAN can also look like a
    credit card, and two classifiers may both flag the same span.
    """
    ordered = sorted(
        findings,
        key=lambda f: (f.validated, f.end - f.start, f.score),
        reverse=True,
    )
    kept: list[Finding] = []
    for f in ordered:
        if any(f.start < k.end and k.start < f.end for k in kept):
            continue
        kept.append(f)
    return sorted(kept, key=lambda f: f.start)
