"""Span-based redaction: classifier-agnostic because it works on offsets,
not patterns — a Presidio finding redacts exactly like a regex finding."""
from __future__ import annotations

from pydantic import BaseModel

from clinigate.boundary.classifier import Finding, resolve_overlaps


class RedactionResult(BaseModel):
    text: str
    findings: list[Finding]


def redact(text: str, findings: list[Finding]) -> RedactionResult:
    """Replace each finding's span with [REDACTED:LABEL], right-to-left so
    earlier offsets stay valid. Overlapping findings are merged to their
    union span first — coverage is never narrowed by overlap resolution."""
    resolved = resolve_overlaps(findings, text)
    out = text
    for f in sorted(resolved, key=lambda f: f.start, reverse=True):
        out = out[:f.start] + f"[REDACTED:{f.label}]" + out[f.end:]
    return RedactionResult(text=out, findings=resolved)
