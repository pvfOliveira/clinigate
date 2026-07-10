"""Tests for the Presidio NER classifier plug-in.

Fast tests inject a fake engine; the two real-engine tests share one
module-scoped classifier (spaCy model load is the slow part, a few seconds).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("presidio_analyzer")

from clinigate.boundary.classifier import ClassifierProtocol
from clinigate.boundary.presidio_classifier import PresidioClassifier

SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "clinic_handbook.md"


def _fake_engine(results):
    """An engine whose analyze() returns canned RecognizerResult-alikes."""
    return SimpleNamespace(analyze=lambda **kwargs: results)


def _result(entity_type: str, start: int, end: int, score: float):
    return SimpleNamespace(entity_type=entity_type, start=start, end=end, score=score)


# ---------------------------------------------------------------- fast tests

def test_satisfies_classifier_protocol():
    clf = PresidioClassifier()
    assert isinstance(clf, ClassifierProtocol)
    assert clf.name == "presidio"


def test_empty_text_returns_empty_without_building_engine():
    clf = PresidioClassifier()
    assert clf.classify("") == []
    assert clf.classify("   \n\t ") == []
    assert clf._engine is None  # lazy: no engine paid for


def test_threshold_filters_low_score_findings():
    text = "Ana lives in Porto"
    clf = PresidioClassifier(score_threshold=0.5)
    clf._engine = _fake_engine([
        _result("PERSON", 0, 3, 0.85),
        _result("LOCATION", 13, 18, 0.49),  # just below threshold -> dropped
    ])
    findings = clf.classify(text)
    assert [f.label for f in findings] == ["PERSON"]

    # Same results, lower threshold -> both pass.
    clf2 = PresidioClassifier(score_threshold=0.3)
    clf2._engine = _fake_engine([
        _result("PERSON", 0, 3, 0.85),
        _result("LOCATION", 13, 18, 0.49),
    ])
    assert [f.label for f in clf2.classify(text)] == ["PERSON", "LOCATION"]


def test_label_mapping_and_deliberate_skips():
    text = "x" * 60
    clf = PresidioClassifier(score_threshold=0.5)
    clf._engine = _fake_engine([
        _result("PERSON", 0, 4, 0.9),
        _result("PHONE_NUMBER", 5, 10, 0.9),
        _result("EMAIL_ADDRESS", 11, 16, 0.9),
        _result("IBAN_CODE", 17, 22, 0.9),
        _result("CREDIT_CARD", 23, 28, 0.9),
        _result("LOCATION", 29, 34, 0.9),
        _result("DATE_TIME", 35, 40, 0.99),   # skipped: too noisy
        _result("NRP", 41, 46, 0.99),          # skipped: not per-patient PII
        _result("US_PASSPORT", 47, 52, 0.99),  # skipped: unmapped
    ])
    findings = clf.classify(text)
    assert [f.label for f in findings] == [
        "PERSON", "PHONE", "EMAIL", "IBAN", "CREDIT_CARD", "LOCATION",
    ]
    for f in findings:
        assert f.classifier == "presidio"
        assert f.validated is False
        assert f.score == 0.9
        assert f.text == text[f.start:f.end]


# --------------------------------------------------------- real-engine tests

@pytest.fixture(scope="module")
def real_clf() -> PresidioClassifier:
    return PresidioClassifier()


def test_person_name_detected_with_correct_span(real_clf):
    text = "Patient Maria Exemplo Silva came in today"
    findings = real_clf.classify(text)
    persons = [f for f in findings if f.label == "PERSON"]
    assert persons, f"no PERSON in {findings!r}"
    (person,) = persons
    # This is the whole point of the plug-in: regex can't do names.
    assert person.text == "Maria Exemplo Silva"
    assert (person.start, person.end) == (8, 27)
    assert person.score >= 0.5
    assert person.classifier == "presidio"
    # DATE_TIME ("today") is deliberately unmapped and must not appear.
    assert all(f.label != "DATE_TIME" for f in findings)


def test_integration_registration_block_from_sample(real_clf):
    handbook = SAMPLES.read_text(encoding="utf-8")
    start = handbook.index("## Patient registration")
    end = handbook.index("## Cancellation policy")
    block = handbook[start:end]

    findings = real_clf.classify(block)
    labels = {f.label for f in findings}

    assert "PERSON" in labels
    assert "EMAIL" in labels
    person_texts = [f.text for f in findings if f.label == "PERSON"]
    # en_core_web_sm over-extends the span across the newline into the next
    # bullet ("Maria Exemplo Silva\n- Cartão de Cidadão") — the name is
    # covered, which is what redaction needs, so we assert containment.
    assert any("Maria Exemplo Silva" in t for t in person_texts)
    email = next(f for f in findings if f.label == "EMAIL")
    assert email.text == "maria.exemplo@example.com"
    # Honest known limit: the PT phone "+351 926 111 222" scores ~0.4 with
    # the English model, below the 0.5 default threshold — the regex
    # classifier is the authority for PT phones.
    assert "PHONE" not in labels
    # Spans must index the original text.
    for f in findings:
        assert block[f.start:f.end] == f.text
