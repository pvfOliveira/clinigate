"""redact(): span-based replacement, right-to-left, overlap-resolved."""
from __future__ import annotations

from clinigate.boundary.classifier import Finding
from clinigate.boundary.redact import RedactionResult, redact
from clinigate.boundary.regex_classifier import RegexClassifier


def mk(label, start, end, text, *, validated=False):
    return Finding(
        label=label, start=start, end=end, text=text,
        classifier="regex", validated=validated,
    )


class TestRedact:
    def test_clean_text_passes_through_byte_identical(self):
        text = "no sensitive content here — só texto clínico genérico"
        result = redact(text, [])
        assert isinstance(result, RedactionResult)
        assert result.text == text
        assert result.findings == []

    def test_single_finding_exact_output(self):
        text = "X ana@ex.pt Y"
        result = redact(text, [mk("EMAIL", 2, 11, "ana@ex.pt")])
        assert result.text == "X [REDACTED:EMAIL] Y"

    def test_multiple_findings_right_to_left_exact_output(self):
        # Two findings: if redaction went left-to-right without offset
        # adjustment the second span would corrupt. Assert the full string.
        text = "X ana@ex.pt Y 123456789 Z"
        findings = [
            mk("EMAIL", 2, 11, "ana@ex.pt"),
            mk("NIF", 14, 23, "123456789", validated=True),
        ]
        result = redact(text, findings)
        assert result.text == "X [REDACTED:EMAIL] Y [REDACTED:NIF] Z"
        assert [f.label for f in result.findings] == ["EMAIL", "NIF"]

    def test_findings_order_does_not_matter(self):
        text = "X ana@ex.pt Y 123456789 Z"
        findings = [
            mk("NIF", 14, 23, "123456789", validated=True),
            mk("EMAIL", 2, 11, "ana@ex.pt"),
        ]
        assert redact(text, findings).text == "X [REDACTED:EMAIL] Y [REDACTED:NIF] Z"

    def test_overlapping_findings_merge_to_union_before_redaction(self):
        # Regression (adversarial review): overlap resolution must never
        # narrow what gets redacted — the union span is covered, labeled by
        # the longest member.
        text = "abcdefghij"
        findings = [
            mk("A", 0, 10, "abcdefghij"),
            mk("B", 2, 6, "cdef", validated=True),
        ]
        result = redact(text, findings)
        assert result.text == "[REDACTED:A]"
        assert [f.label for f in result.findings] == ["A"]

    def test_partial_overlap_covers_both_remainders(self):
        # 'maria.silva.123456789@clinic.pt' class of leak: neither finding's
        # non-overlapped remainder may survive redaction.
        text = "0123456789ABCDEF"
        findings = [mk("X", 0, 10, text[0:10]), mk("Y", 6, 14, text[6:14])]
        result = redact(text, findings)
        assert result.text == "[REDACTED:X]EF"

    def test_round_trip_with_real_classifier(self):
        secrets = {
            "EMAIL": "ana.silva@example.com",
            "NIF": "123456789",
            "IBAN": "PT50000201231234567890154",
            "CREDIT_CARD": "4111 1111 1111 1111",
        }
        # NOTE: the card must not be immediately followed by "." — the
        # CREDIT_CARD lookahead (?![\d.]) misses cards at sentence end
        # (documented as xfail in test_boundary_classifier.py).
        text = (
            f"Doente: email {secrets['EMAIL']}, NIF {secrets['NIF']}, "
            f"IBAN {secrets['IBAN']}, cartão {secrets['CREDIT_CARD']}, obrigado"
        )
        clf = RegexClassifier()
        result = redact(text, clf.classify(text))
        for label, value in secrets.items():
            assert value not in result.text, f"{label} leaked through redaction"
            assert f"[REDACTED:{label}]" in result.text
        assert len(result.findings) == 4
