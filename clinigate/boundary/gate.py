"""The egress gate, now a thin adapter over the portcullis library.

Local calls are trusted (the whole point of local-first) and pass through
unclassified -- but still audited. Cloud calls go through portcullis's
Gate: every configured classifier runs, overlaps resolve, policy decides
redact/block, and every decision lands in the JSONL audit.

Historical note: the boundary package used to vendor all of this; it was
extracted into the portcullis library, and this adapter keeps clinigate's
public surface (guard -> str, EgressBlockedError, local bypass) stable.
Tie-break nuance vs the old vendored code: overlap-resolution attribution
now breaks ties by (span length, confidence) -- the old `validated` flag
is gone (checksum-validated and pattern-only findings both default to
confidence 1.0 until the library's calibration tier lands).
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from portcullis import AuditLog, ClassifierProtocol, Finding, Gate, Policy
from portcullis.classifiers.regex import RegexClassifier
from portcullis.patterns import generic, pt

from clinigate.errors import ConfigurationError, EgressBlockedError


class EgressGate:
    def __init__(
        self,
        classifiers: Sequence[ClassifierProtocol],
        audit: AuditLog,
        policy: str = "redact",
    ):
        if policy not in ("redact", "block"):
            raise ConfigurationError(f"Unknown boundary policy '{policy}'.")
        self.classifiers = list(classifiers)
        self.audit = audit
        self.policy = policy
        self._gate = Gate(self.classifiers, policy=Policy(default=policy), audit=audit)

    def inspect(self, text: str) -> list[Finding]:
        """Run every plug-in and resolve cross-classifier overlaps."""
        return self._gate.inspect(text)

    def _local_allow(self, text: str, destination: str) -> str:
        self.audit.record(
            channel="chat", destination=destination, decision="allow",
            labels=[], n_findings=0, original=text, text_out=text,
        )
        return text

    def _finish(self, result, destination: str) -> str:
        if result.decision == "block":
            labels = dict(Counter(f.label for f in result.findings))
            raise EgressBlockedError(
                f"Egress to {destination} blocked: found {labels}."
            )
        return result.text

    def guard(self, text: str, destination: str) -> str:
        """Gate one outbound payload. Returns the text that may cross."""
        if destination == "local":
            return self._local_allow(text, destination)
        return self._finish(
            self._gate.guard(text, channel="chat", destination=destination), destination
        )

    async def aguard(self, text: str, destination: str) -> str:
        """Async twin of guard -- classification runs off the event loop."""
        if destination == "local":
            return self._local_allow(text, destination)
        return self._finish(
            await self._gate.aguard(text, channel="chat", destination=destination), destination
        )


def build_gate(config) -> EgressGate:
    """Assemble the gate from config: named plug-ins, audit path, policy."""
    classifiers = []
    for name in config.boundary.classifiers:
        if name == "regex":
            classifiers.append(RegexClassifier([*generic.PATTERNS, *pt.PATTERNS]))
        elif name == "presidio":
            from portcullis.classifiers.presidio import PresidioClassifier
            classifiers.append(PresidioClassifier())
        else:
            raise ConfigurationError(f"Unknown boundary classifier '{name}'.")
    audit = AuditLog(config.boundary.audit_path)
    return EgressGate(classifiers, audit, policy=config.boundary.policy)
