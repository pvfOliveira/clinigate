"""EgressGate: thin adapter over portcullis -- trusted-local passthrough,
cloud classify->redact/block, aguard parity, build_gate wiring."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from portcullis.patterns import generic, pt

from clinigate.boundary import AuditLog, RegexClassifier
from clinigate.boundary.gate import EgressGate, build_gate
from clinigate.config import BoundaryConfig
from clinigate.errors import ConfigurationError, EgressBlockedError

EMAIL = "ana.silva@example.com"
NIF = "123456789"  # checksum-valid PT_NIF
PII_TEXT = f"Doente {EMAIL}, NIF {NIF}, consulta amanhã."
CLEAN_TEXT = "Qual é a dose habitual de paracetamol para adultos?"


def make_regex_classifier() -> RegexClassifier:
    return RegexClassifier([*generic.PATTERNS, *pt.PATTERNS])


def make_gate(tmp_path, policy="redact"):
    audit = AuditLog(tmp_path / "audit.jsonl")
    return EgressGate([make_regex_classifier()], audit, policy=policy)


class TestLocalDestination:
    def test_pii_text_passes_unchanged_and_audited(self, tmp_path):
        gate = make_gate(tmp_path)
        out = gate.guard(PII_TEXT, "local")
        assert out == PII_TEXT  # trusted-local: not even classified
        rec = gate.audit.records[-1]
        assert rec.decision == "allow"
        assert rec.destination == "local"
        assert rec.labels == []
        assert rec.n_findings == 0
        assert rec.chars_in == rec.chars_out == len(PII_TEXT)


class TestCloudDestination:
    def test_clean_text_allowed(self, tmp_path):
        gate = make_gate(tmp_path)
        out = gate.guard(CLEAN_TEXT, "cloud:anthropic")
        assert out == CLEAN_TEXT
        rec = gate.audit.records[-1]
        assert rec.decision == "allow"
        assert rec.labels == []

    def test_pii_redacted(self, tmp_path):
        gate = make_gate(tmp_path)
        out = gate.guard(PII_TEXT, "cloud:anthropic")
        assert EMAIL not in out
        assert NIF not in out
        assert "[REDACTED:EMAIL]" in out
        assert "[REDACTED:PT_NIF]" in out
        rec = gate.audit.records[-1]
        assert rec.decision == "redact"
        assert sorted(rec.labels) == ["EMAIL", "PT_NIF"]
        assert rec.chars_in == len(PII_TEXT)
        assert rec.chars_out == len(out)

    def test_block_policy_raises_and_still_audits(self, tmp_path):
        gate = make_gate(tmp_path, policy="block")
        with pytest.raises(EgressBlockedError) as excinfo:
            gate.guard(PII_TEXT, "cloud:anthropic")
        assert "EMAIL" in str(excinfo.value)
        assert "PT_NIF" in str(excinfo.value)
        rec = gate.audit.records[-1]
        assert rec.decision == "block"
        assert sorted(rec.labels) == ["EMAIL", "PT_NIF"]
        assert rec.chars_out == 0
        # And the block is on disk, not just in memory.
        assert '"block"' in (tmp_path / "audit.jsonl").read_text()

    def test_block_policy_allows_clean_text(self, tmp_path):
        gate = make_gate(tmp_path, policy="block")
        assert gate.guard(CLEAN_TEXT, "cloud:anthropic") == CLEAN_TEXT
        assert gate.audit.records[-1].decision == "allow"


class TestAguardParity:
    async def test_local_bypass(self, tmp_path):
        gate = make_gate(tmp_path)
        out = await gate.aguard(PII_TEXT, "local")
        assert out == PII_TEXT
        assert gate.audit.records[-1].decision == "allow"

    async def test_pii_redacted_same_as_sync(self, tmp_path):
        gate = make_gate(tmp_path)
        out = await gate.aguard(PII_TEXT, "cloud:anthropic")
        assert EMAIL not in out
        assert "[REDACTED:EMAIL]" in out
        assert "[REDACTED:PT_NIF]" in out
        assert gate.audit.records[-1].decision == "redact"

    async def test_block_policy_raises(self, tmp_path):
        gate = make_gate(tmp_path, policy="block")
        with pytest.raises(EgressBlockedError):
            await gate.aguard(PII_TEXT, "cloud:anthropic")
        assert gate.audit.records[-1].decision == "block"


class TestInspect:
    def test_cross_classifier_overlaps_resolved(self, tmp_path):
        gate = make_gate(tmp_path)
        findings = gate.inspect(PII_TEXT)
        assert sorted(f.label for f in findings) == ["EMAIL", "PT_NIF"]
        # Non-overlapping, ordered by start.
        assert findings == sorted(findings, key=lambda f: f.start)


class TestPolicyValidation:
    def test_invalid_policy_raises_configuration_error(self, tmp_path):
        with pytest.raises(ConfigurationError):
            EgressGate([make_regex_classifier()], AuditLog(None), policy="allow-all")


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


class TestAuditJsonlNeverContainsText:
    def test_jsonl_never_contains_sensitive_text(self, tmp_path):
        # Ported from the old vendored test_boundary_audit.py: the JSONL
        # compliance artifact must never carry the raw payload, only a hash.
        audit_path = tmp_path / "audit.jsonl"
        gate = EgressGate([make_regex_classifier()], AuditLog(audit_path), policy="redact")
        gate.guard(PII_TEXT, "cloud:anthropic")
        raw = audit_path.read_text()
        assert EMAIL not in raw
        assert NIF not in raw
        assert PII_TEXT not in raw
