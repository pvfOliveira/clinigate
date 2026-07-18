"""The egress boundary: pluggable PII classification, redaction, audit.

Now a thin adapter over the portcullis library (see gate.py's docstring).
These re-exports keep clinigate's existing import surface (`from
clinigate.boundary import ...`) stable for callers and tests.
"""
from portcullis import AuditLog, ClassifierProtocol, Finding, RegexClassifier, load_audit
from portcullis.audit.jsonl import AuditRecord

from clinigate.boundary.gate import EgressGate, build_gate

__all__ = [
    "AuditLog", "AuditRecord", "load_audit",
    "ClassifierProtocol", "Finding",
    "EgressGate", "build_gate",
    "RegexClassifier",
]
