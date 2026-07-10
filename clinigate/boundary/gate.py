"""The egress gate: classify -> redact/block -> audit, at the trust edge.

Local calls are trusted (the whole point of local-first) and pass through
unclassified — but still audited, so the log shows every egress decision.
Cloud calls are classified by every configured plug-in; findings are either
redacted out of the payload or block the call, per policy.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from clinigate.boundary.audit import AuditLog
from clinigate.boundary.classifier import ClassifierProtocol, Finding, resolve_overlaps
from clinigate.boundary.redact import redact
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

    def inspect(self, text: str) -> list[Finding]:
        """Run every plug-in and resolve cross-classifier overlaps."""
        findings: list[Finding] = []
        for clf in self.classifiers:
            findings.extend(clf.classify(text))
        return resolve_overlaps(findings, text)

    def guard(self, text: str, destination: str) -> str:
        """Gate one outbound payload. Returns the text that may cross."""
        if destination == "local":
            self.audit.record(
                destination=destination, decision="allow", labels={},
                classifiers=[], original_text=text, final_text=text,
            )
            return text

        names = [c.name for c in self.classifiers]
        findings = self.inspect(text)
        labels = dict(Counter(f.label for f in findings))
        if not findings:
            self.audit.record(
                destination=destination, decision="allow", labels={},
                classifiers=names, original_text=text, final_text=text,
            )
            return text
        if self.policy == "block":
            self.audit.record(
                destination=destination, decision="block", labels=labels,
                classifiers=names, original_text=text, final_text="",
            )
            raise EgressBlockedError(
                f"Egress to {destination} blocked: found {labels}."
            )
        result = redact(text, findings)
        self.audit.record(
            destination=destination, decision="redact", labels=labels,
            classifiers=names, original_text=text, final_text=result.text,
        )
        return result.text


def build_gate(config) -> EgressGate:
    """Assemble the gate from config: named plug-ins, audit path, policy."""
    classifiers: list[ClassifierProtocol] = []
    for name in config.boundary.classifiers:
        if name == "regex":
            from clinigate.boundary.regex_classifier import RegexClassifier
            classifiers.append(RegexClassifier())
        elif name == "presidio":
            from clinigate.boundary.presidio_classifier import PresidioClassifier
            classifiers.append(PresidioClassifier())
        else:
            raise ConfigurationError(f"Unknown boundary classifier '{name}'.")
    audit = AuditLog(config.boundary.audit_path)
    return EgressGate(classifiers, audit, policy=config.boundary.policy)
