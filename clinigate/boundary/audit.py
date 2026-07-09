"""Append-only egress audit: every decision is recorded, allow AND deny.

What is logged: labels + counts, decision, destination, and a hash prefix of
the original text — never the sensitive text itself. The JSONL file is the
compliance artifact ("what crossed the boundary, when, redacted how").
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel


class AuditRecord(BaseModel):
    ts: str                    # UTC ISO-8601
    destination: str           # "local" | "cloud:<provider>"
    decision: str              # "allow" | "redact" | "block"
    labels: dict[str, int]     # finding label -> count (empty when clean)
    classifiers: list[str]     # plug-ins that ran (empty for trusted-local)
    text_sha256: str           # first 16 hex chars of the ORIGINAL text hash
    chars_in: int
    chars_out: int             # length after redaction (== chars_in unless redacted)


class AuditLog:
    """In-memory record list, optionally mirrored to an append-only JSONL file."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[AuditRecord] = []

    def record(
        self, *, destination: str, decision: str, labels: dict[str, int],
        classifiers: list[str], original_text: str, final_text: str,
    ) -> AuditRecord:
        rec = AuditRecord(
            ts=datetime.now(timezone.utc).isoformat(),
            destination=destination,
            decision=decision,
            labels=labels,
            classifiers=classifiers,
            text_sha256=hashlib.sha256(original_text.encode()).hexdigest()[:16],
            chars_in=len(original_text),
            chars_out=len(final_text),
        )
        self.records.append(rec)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as fh:
                fh.write(json.dumps(rec.model_dump()) + "\n")
        return rec


def load_audit(path: str | Path, last: int = 20) -> list[AuditRecord]:
    """Read the last `last` records back from a JSONL audit file."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    return [AuditRecord(**json.loads(line)) for line in lines[-last:]]
