"""EgressGate: trusted-local passthrough, cloud classify->redact/block, build_gate."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from clinigate.boundary.audit import AuditLog
from clinigate.boundary.gate import EgressGate, build_gate
from clinigate.boundary.regex_classifier import RegexClassifier
from clinigate.config import BoundaryConfig
from clinigate.errors import ConfigurationError, EgressBlockedError

EMAIL = "ana.silva@example.com"
NIF = "123456789"
PII_TEXT = f"Doente {EMAIL}, NIF {NIF}, consulta amanhã."
CLEAN_TEXT = "Qual é a dose habitual de paracetamol para adultos?"


def make_gate(tmp_path, policy="redact"):
    audit = AuditLog(tmp_path / "audit.jsonl")
    return EgressGate([RegexClassifier()], audit, policy=policy)


class TestLocalDestination:
    def test_pii_text_passes_unchanged_and_audited(self, tmp_path):
        gate = make_gate(tmp_path)
        out = gate.guard(PII_TEXT, "local")
        assert out == PII_TEXT  # trusted-local: not even classified
        rec = gate.audit.records[-1]
        assert rec.decision == "allow"
        assert rec.destination == "local"
        assert rec.labels == {}
        assert rec.classifiers == []  # no plug-in ran
        assert rec.chars_in == rec.chars_out == len(PII_TEXT)


class TestCloudDestination:
    def test_clean_text_allowed(self, tmp_path):
        gate = make_gate(tmp_path)
        out = gate.guard(CLEAN_TEXT, "cloud:anthropic")
        assert out == CLEAN_TEXT
        rec = gate.audit.records[-1]
        assert rec.decision == "allow"
        assert rec.labels == {}
        assert rec.classifiers == ["regex"]  # classifiers DID run

    def test_pii_redacted(self, tmp_path):
        gate = make_gate(tmp_path)
        out = gate.guard(PII_TEXT, "cloud:anthropic")
        assert EMAIL not in out
        assert NIF not in out
        assert "[REDACTED:EMAIL]" in out
        assert "[REDACTED:NIF]" in out
        rec = gate.audit.records[-1]
        assert rec.decision == "redact"
        assert rec.labels == {"EMAIL": 1, "NIF": 1}
        assert rec.classifiers == ["regex"]
        assert rec.chars_in == len(PII_TEXT)
        assert rec.chars_out == len(out)

    def test_block_policy_raises_and_still_audits(self, tmp_path):
        gate = make_gate(tmp_path, policy="block")
        with pytest.raises(EgressBlockedError):
            gate.guard(PII_TEXT, "cloud:anthropic")
        rec = gate.audit.records[-1]
        assert rec.decision == "block"
        assert rec.labels == {"EMAIL": 1, "NIF": 1}
        assert rec.chars_out == 0
        # And the block is on disk, not just in memory.
        assert '"block"' in (tmp_path / "audit.jsonl").read_text()

    def test_block_policy_allows_clean_text(self, tmp_path):
        gate = make_gate(tmp_path, policy="block")
        assert gate.guard(CLEAN_TEXT, "cloud:anthropic") == CLEAN_TEXT
        assert gate.audit.records[-1].decision == "allow"


class TestInspect:
    def test_cross_classifier_overlaps_resolved(self, tmp_path):
        gate = make_gate(tmp_path)
        findings = gate.inspect(PII_TEXT)
        assert sorted(f.label for f in findings) == ["EMAIL", "NIF"]
        # Non-overlapping, ordered by start.
        assert findings == sorted(findings, key=lambda f: f.start)


class TestPolicyValidation:
    def test_invalid_policy_raises_configuration_error(self, tmp_path):
        with pytest.raises(ConfigurationError):
            EgressGate([RegexClassifier()], AuditLog(None), policy="allow-all")


class TestBuildGate:
    def config(self, tmp_path, **overrides):
        boundary = BoundaryConfig(
            audit_path=str(tmp_path / "audit.jsonl"), **overrides
        )
        return SimpleNamespace(boundary=boundary)

    def test_builds_regex_gate_from_config(self, tmp_path):
        gate = build_gate(self.config(tmp_path))
        assert isinstance(gate, EgressGate)
        assert gate.policy == "redact"
        assert [c.name for c in gate.classifiers] == ["regex"]
        assert gate.audit.path == tmp_path / "audit.jsonl"

    def test_unknown_classifier_raises(self, tmp_path):
        cfg = self.config(tmp_path, classifiers=["telepathy"])
        with pytest.raises(ConfigurationError):
            build_gate(cfg)

    def test_block_policy_propagates(self, tmp_path):
        gate = build_gate(self.config(tmp_path, policy="block"))
        assert gate.policy == "block"
