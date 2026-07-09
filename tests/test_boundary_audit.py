"""AuditLog / load_audit: every decision recorded, sensitive text never logged."""
from __future__ import annotations

import hashlib
import json

from clinigate.boundary.audit import AuditLog, AuditRecord, load_audit

EMAIL = "ana.silva@example.com"
PII_TEXT = f"contact {EMAIL} please"
REDACTED_TEXT = "contact [REDACTED:EMAIL] please"


def write_three_decisions(path) -> AuditLog:
    log = AuditLog(path)
    log.record(
        destination="local", decision="allow", labels={}, classifiers=[],
        original_text=PII_TEXT, final_text=PII_TEXT,
    )
    log.record(
        destination="cloud:anthropic", decision="redact",
        labels={"EMAIL": 1}, classifiers=["regex"],
        original_text=PII_TEXT, final_text=REDACTED_TEXT,
    )
    log.record(
        destination="cloud:anthropic", decision="block",
        labels={"EMAIL": 1}, classifiers=["regex"],
        original_text=PII_TEXT, final_text="",
    )
    return log


class TestAuditLog:
    def test_all_three_decisions_recorded(self, tmp_path):
        log = write_three_decisions(tmp_path / "audit.jsonl")
        assert [r.decision for r in log.records] == ["allow", "redact", "block"]

    def test_record_fields_populated(self, tmp_path):
        log = write_three_decisions(tmp_path / "audit.jsonl")
        allow, redact_rec, block = log.records

        expected_hash = hashlib.sha256(PII_TEXT.encode()).hexdigest()[:16]
        for rec in log.records:
            assert rec.text_sha256 == expected_hash
            assert len(rec.text_sha256) == 16
            assert rec.chars_in == len(PII_TEXT)
            assert rec.ts  # UTC ISO-8601 timestamp present

        assert allow.chars_out == len(PII_TEXT)
        assert allow.labels == {}
        assert allow.classifiers == []
        assert redact_rec.chars_out == len(REDACTED_TEXT)
        assert redact_rec.labels == {"EMAIL": 1}
        assert redact_rec.classifiers == ["regex"]
        assert block.chars_out == 0

    def test_jsonl_never_contains_sensitive_text(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        write_three_decisions(path)
        raw = path.read_text()
        assert EMAIL not in raw
        assert PII_TEXT not in raw

    def test_jsonl_is_valid_append_only_lines(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        write_three_decisions(path)
        lines = path.read_text().splitlines()
        assert len(lines) == 3
        for line in lines:
            AuditRecord(**json.loads(line))  # every line parses back

    def test_no_path_keeps_records_in_memory_only(self, tmp_path):
        log = AuditLog(None)
        log.record(
            destination="local", decision="allow", labels={}, classifiers=[],
            original_text="x", final_text="x",
        )
        assert len(log.records) == 1
        assert log.path is None

    def test_parent_dirs_created(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "audit.jsonl"
        write_three_decisions(path)
        assert path.exists()


class TestLoadAudit:
    def test_round_trips_records(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = write_three_decisions(path)
        loaded = load_audit(path)
        assert loaded == log.records

    def test_last_n_returns_tail(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = write_three_decisions(path)
        loaded = load_audit(path, last=2)
        assert loaded == log.records[-2:]
        assert [r.decision for r in loaded] == ["redact", "block"]

    def test_missing_file_returns_empty(self, tmp_path):
        assert load_audit(tmp_path / "nope.jsonl") == []
