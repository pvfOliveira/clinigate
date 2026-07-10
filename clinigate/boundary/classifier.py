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


def resolve_overlaps(findings: list[Finding], text: str | None = None) -> list[Finding]:
    """Merge overlapping findings so COVERAGE is never lost.

    Overlapping findings collapse into ONE finding spanning their union;
    only the label attribution is resolved (longest span wins, then
    validated, then score). Dropping the "loser" instead would leak its
    non-overlapped remainder: in 'maria.silva.123456789@clinic.pt' the
    embedded checksum-valid NIF must not shrink redaction to just the
    digits — the whole email span is covered, labeled EMAIL.

    `text` (the original input) lets a merged finding carry the exact
    union slice; without it the representative's text is kept.
    """
    if not findings:
        return []
    ordered = sorted(findings, key=lambda f: (f.start, -(f.end - f.start)))
    clusters: list[list[Finding]] = [[ordered[0]]]
    for f in ordered[1:]:
        if f.start < max(m.end for m in clusters[-1]):
            clusters[-1].append(f)
        else:
            clusters.append([f])
    out: list[Finding] = []
    for cluster in clusters:
        rep = max(cluster, key=lambda f: (f.end - f.start, f.validated, f.score))
        if len(cluster) == 1:
            out.append(rep)
            continue
        start = min(m.start for m in cluster)
        end = max(m.end for m in cluster)
        out.append(Finding(
            label=rep.label, start=start, end=end,
            text=text[start:end] if text is not None else rep.text,
            classifier=rep.classifier, score=rep.score, validated=rep.validated,
        ))
    return out
