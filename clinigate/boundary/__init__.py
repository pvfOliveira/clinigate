"""The egress boundary: pluggable PII classification, redaction, audit."""
from clinigate.boundary.audit import AuditLog, AuditRecord, load_audit
from clinigate.boundary.classifier import ClassifierProtocol, Finding, resolve_overlaps
from clinigate.boundary.gate import EgressGate, build_gate
from clinigate.boundary.redact import RedactionResult, redact
from clinigate.boundary.regex_classifier import RegexClassifier

__all__ = [
    "AuditLog", "AuditRecord", "load_audit",
    "ClassifierProtocol", "Finding", "resolve_overlaps",
    "EgressGate", "build_gate",
    "RedactionResult", "redact",
    "RegexClassifier",
]
