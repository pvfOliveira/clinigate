"""RegexClassifier + resolve_overlaps: positive/negative per label, checksum
boundaries, context gating, overlap resolution. Security-critical — assert
full Finding structs, not just truthiness."""
from __future__ import annotations

from clinigate.boundary.classifier import Finding, resolve_overlaps
from clinigate.boundary.regex_classifier import (
    RegexClassifier,
    cc_cidadao_valid,
    iban_valid,
    luhn_valid,
    nif_valid,
)

CLF = RegexClassifier()

# Known-valid reference values.
VALID_NIF = "123456789"
VALID_IBAN = "PT50000201231234567890154"
VALID_IBAN_SPACED = "PT50 0002 0123 1234 5678 9015 4"
VALID_CARD = "4111 1111 1111 1111"
VALID_CC = "123456780ZZ0"


def only(findings: list[Finding]) -> Finding:
    assert len(findings) == 1, f"expected exactly one finding, got {findings}"
    return findings[0]


# ---------------------------------------------------------------- validators

class TestValidators:
    def test_luhn_valid_known_card(self):
        assert luhn_valid(VALID_CARD) is True

    def test_luhn_rejects_off_by_one(self):
        assert luhn_valid("4111 1111 1111 1112") is False

    def test_luhn_rejects_too_short(self):
        assert luhn_valid("4111 1111 1111") is False  # 12 digits < 13

    def test_nif_valid_known(self):
        assert nif_valid(VALID_NIF) is True

    def test_nif_rejects_off_by_one_check_digit(self):
        assert nif_valid("123456780") is False

    def test_nif_rejects_wrong_length(self):
        assert nif_valid("12345678") is False
        assert nif_valid("1234567890") is False

    def test_iban_valid_known(self):
        assert iban_valid(VALID_IBAN) is True

    def test_iban_valid_spaced(self):
        assert iban_valid(VALID_IBAN_SPACED) is True

    def test_iban_rejects_one_changed_digit(self):
        assert iban_valid("PT50000201231234567890155") is False

    def test_iban_rejects_malformed(self):
        assert iban_valid("PT50") is False
        assert iban_valid("50PT000201231234567890154") is False

    def test_cc_cidadao_valid_known(self):
        assert cc_cidadao_valid(VALID_CC) is True

    def test_cc_cidadao_rejects_off_by_one(self):
        assert cc_cidadao_valid("123456780ZZ1") is False

    def test_cc_cidadao_rejects_wrong_shape(self):
        assert cc_cidadao_valid("123456780Z00") is False


# --------------------------------------------------- per-label positive/negative

class TestEmail:
    def test_positive_full_struct(self):
        text = "contact ana.silva@example.com please"
        f = only(CLF.classify(text))
        assert f == Finding(
            label="EMAIL", start=8, end=29, text="ana.silva@example.com",
            classifier="regex", score=1.0, validated=False,
        )
        assert text[f.start:f.end] == "ana.silva@example.com"

    def test_negative_no_at_sign(self):
        assert CLF.classify("contact ana.silva at example dot com") == []


class TestNif:
    def test_positive_full_struct(self):
        text = f"o NIF do doente é {VALID_NIF}."
        f = only(CLF.classify(text))
        assert f.label == "NIF"
        assert (f.start, f.end) == (18, 27)
        assert text[f.start:f.end] == VALID_NIF
        assert f.text == VALID_NIF
        assert f.classifier == "regex"
        assert f.validated is True

    def test_positive_official_spaced_grouping(self):
        # Regression (adversarial review): invoices print NIFs as 3-3-3.
        f = only(CLF.classify("NIF: 123 456 789 on the invoice"))
        assert f.label == "NIF"
        assert f.text == "123 456 789"
        assert f.validated is True

    def test_negative_spaced_grouping_failing_checksum(self):
        assert CLF.classify("NIF: 123 456 780 on the invoice") == []

    def test_nif_inside_email_redacts_whole_email(self):
        # Regression (adversarial review): the checksum-valid NIF embedded in
        # the address must not shrink coverage — the whole EMAIL is one finding.
        from clinigate.boundary.redact import redact
        text = "Send results to maria.silva.123456789@clinicasaude.pt"
        findings = CLF.classify(text)
        assert [f.label for f in findings] == ["EMAIL"]
        assert redact(text, findings).text == "Send results to [REDACTED:EMAIL]"

    def test_negative_fails_mod11_by_one(self):
        # Same 9-digit shape, check digit off by one: must NOT be reported.
        assert CLF.classify("o NIF do doente é 123456780.") == []

    def test_negative_9x_range_excluded_even_if_checksum_would_pass(self):
        # NIFs starting with 9 are indistinguishable from mobiles; pattern
        # excludes the whole 9x range by design.
        findings = CLF.classify("998765430")
        assert all(f.label != "NIF" for f in findings)


class TestIban:
    def test_positive_compact(self):
        text = f"transferir para {VALID_IBAN} hoje"
        f = only(CLF.classify(text))
        assert f.label == "IBAN"
        assert (f.start, f.end) == (16, 16 + len(VALID_IBAN))
        assert f.text == VALID_IBAN
        assert f.validated is True
        assert f.classifier == "regex"

    def test_positive_spaced_single_finding(self):
        text = f"IBAN {VALID_IBAN_SPACED} ok"
        f = only(CLF.classify(text))
        assert f.label == "IBAN"
        assert f.text == VALID_IBAN_SPACED
        assert (f.start, f.end) == (5, 5 + len(VALID_IBAN_SPACED))

    def test_negative_one_digit_changed_fails_mod97(self):
        assert CLF.classify("transferir para PT50000201231234567890155 hoje") == []


class TestCreditCard:
    def test_positive_full_struct(self):
        text = f"card {VALID_CARD} exp 12/29"
        f = only(CLF.classify(text))
        assert f.label == "CREDIT_CARD"
        assert (f.start, f.end) == (5, 5 + len(VALID_CARD))
        assert f.text == VALID_CARD
        assert f.validated is True

    def test_negative_16_digits_failing_luhn(self):
        assert CLF.classify("card 4111 1111 1111 1112 exp 12/29") == []

    def test_positive_card_at_sentence_end_followed_by_period(self):
        # Regression: the old lookahead (?![\d.]) treated a sentence-ending
        # period as a decimal continuation and missed the card entirely.
        f = only(CLF.classify(f"pagar com {VALID_CARD}."))
        assert f.label == "CREDIT_CARD"
        assert f.text == VALID_CARD


class TestCartaoCidadao:
    def test_positive_full_struct(self):
        text = f"CC n. {VALID_CC} emitido em Lisboa"
        f = only(CLF.classify(text))
        assert f.label == "CC_CIDADAO"
        assert (f.start, f.end) == (6, 6 + len(VALID_CC))
        assert f.text == VALID_CC
        assert f.validated is True

    def test_negative_bad_check_digit(self):
        assert CLF.classify("CC n. 123456780ZZ1 emitido em Lisboa") == []


class TestPhonePt:
    def test_positive_full_struct(self):
        text = "ligar para 912 345 678 amanhã"
        f = only(CLF.classify(text))
        assert f.label == "PHONE_PT"
        assert (f.start, f.end) == (11, 22)
        assert f.text == "912 345 678"
        assert f.validated is False

    def test_positive_with_country_code(self):
        f = only(CLF.classify("tel +351 212 345 678"))
        assert f.label == "PHONE_PT"
        assert f.text == "+351 212 345 678"

    def test_positive_with_00351_dialing_prefix(self):
        # Regression (adversarial review): the 00-dialing form was missed.
        f = only(CLF.classify("tel 00351 912 345 678"))
        assert f.label == "PHONE_PT"
        assert f.text == "00351 912 345 678"

    def test_negative_invalid_mobile_prefix(self):
        # 98x is not a PT mobile prefix (only 91/92/93/96).
        assert CLF.classify("ligar para 984 345 678 amanhã") == []


class TestSnsUtenteContextGating:
    def test_bare_nine_digit_number_not_flagged(self):
        assert CLF.classify("987654321") == []

    def test_utente_context_flags_digits_only(self):
        text = "utente n.º 987654321"
        f = only(CLF.classify(text))
        assert f == Finding(
            label="SNS_UTENTE", start=11, end=20, text="987654321",
            classifier="regex", score=1.0, validated=False,
        )
        # Span covers only the digits, not the "utente" cue.
        assert text[f.start:f.end] == "987654321"

    def test_sns_cue_also_gates(self):
        f = only(CLF.classify("SNS: 987654321"))
        assert f.label == "SNS_UTENTE"
        assert f.text == "987654321"

    def test_spaced_grouping_with_cue(self):
        # Regression (adversarial review): utente numbers print as 3-3-3 too.
        f = only(CLF.classify("utente n.º 987 654 321"))
        assert f.label == "SNS_UTENTE"
        assert f.text == "987 654 321"


class TestDateOfBirthContextGating:
    def test_bare_date_not_flagged(self):
        assert CLF.classify("12/03/1980") == []

    def test_born_cue_flags_date_only(self):
        text = "born 12/03/1980"
        f = only(CLF.classify(text))
        assert f == Finding(
            label="DATE_OF_BIRTH", start=5, end=15, text="12/03/1980",
            classifier="regex", score=1.0, validated=False,
        )
        assert text[f.start:f.end] == "12/03/1980"

    def test_portuguese_cue(self):
        f = only(CLF.classify("data de nascimento: 01-02-1975"))
        assert f.label == "DATE_OF_BIRTH"
        assert f.text == "01-02-1975"


class TestPostalCode:
    def test_positive_full_struct(self):
        text = "morada: Rua X, 1000-205 Lisboa"
        f = only(CLF.classify(text))
        assert f.label == "POSTAL_CODE_PT"
        assert (f.start, f.end) == (15, 23)
        assert f.text == "1000-205"
        assert f.validated is False

    def test_negative_wrong_shape(self):
        assert CLF.classify("codigo 1000-20 incompleto") == []


# ------------------------------------------------------------ overlap resolution

def mk(label, start, end, *, validated=False, score=1.0, clf="regex"):
    return Finding(
        label=label, start=start, end=end, text="x" * (end - start),
        classifier=clf, score=score, validated=validated,
    )


class TestResolveOverlaps:
    def test_overlap_merges_to_union_span_never_narrows_coverage(self):
        # Regression (adversarial review): a shorter validated finding inside
        # a longer one must NOT shrink coverage to its own span — the merged
        # finding covers the union, attributed to the longest member.
        outer = mk("CREDIT_CARD", 0, 25, validated=False)
        inner = mk("NIF", 2, 11, validated=True)
        kept = resolve_overlaps([outer, inner])
        assert len(kept) == 1
        assert (kept[0].start, kept[0].end) == (0, 25)
        assert kept[0].label == "CREDIT_CARD"

    def test_longer_beats_shorter_when_both_unvalidated(self):
        long = mk("IBAN", 0, 25)
        short = mk("PHONE_PT", 5, 14)
        assert resolve_overlaps([short, long]) == [long]

    def test_higher_score_wins_same_span(self):
        strong = mk("EMAIL", 0, 10, score=0.9, clf="presidio")
        weak = mk("PERSON", 0, 10, score=0.5, clf="presidio")
        assert resolve_overlaps([weak, strong]) == [strong]

    def test_non_overlapping_all_kept_sorted_by_start(self):
        a = mk("EMAIL", 20, 30)
        b = mk("NIF", 0, 9, validated=True)
        assert resolve_overlaps([a, b]) == [b, a]

    def test_adjacent_spans_do_not_overlap(self):
        a = mk("EMAIL", 0, 5)
        b = mk("NIF", 5, 14)
        assert resolve_overlaps([a, b]) == [a, b]

    def test_empty_input(self):
        assert resolve_overlaps([]) == []

    def test_classifier_output_iban_yields_single_winner(self):
        # The spaced IBAN's digit groups are the classic double-match bait
        # (credit-card / phone shaped substrings); the classifier must emit
        # exactly one validated IBAN finding, nothing else.
        text = f"pagar via {VALID_IBAN_SPACED} obrigado"
        findings = CLF.classify(text)
        assert [f.label for f in findings] == ["IBAN"]
        assert findings[0].validated is True
