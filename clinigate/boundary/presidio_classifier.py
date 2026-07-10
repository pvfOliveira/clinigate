"""Presidio NER classifier plug-in — the one that catches NAMES.

The regex classifier is deterministic and checksum-gated, but it cannot know
that "Maria Exemplo Silva" is a person — recognizing names requires a trained
NER model. That is exactly why this plug-in exists: Presidio's AnalyzerEngine
(spaCy `en_core_web_sm` underneath) tags person names, plus a few structured
entities as a second opinion (email, phone, IBAN, credit card, location).

Configuration choices, made explicit:
- spaCy model is pinned to **en_core_web_sm** via NlpEngineProvider — the
  Presidio default wants en_core_web_lg, which is not installed here.
- Engine construction is LAZY (first classify() call) and cached on the
  instance: building the analyzer loads the spaCy model and takes seconds,
  and the boundary package must stay cheap to import.
- DATE_TIME is deliberately NOT mapped: it is far too noisy — on the sample
  handbook it flags "today", generic dates, and even misreads the 9-digit
  SNS utente number as a date. Birth dates are handled with context cues by
  the regex classifier instead.
- NRP (nationality/religious/political group) is deliberately NOT mapped:
  group words are not per-patient PII for this boundary, and the sm model's
  NORP hits are noisy.
- Language is "en" (the sm model is English). Portuguese names embedded in
  English text still tag as PERSON in practice — verified on the sample
  handbook — but scores come from an English model, so structured PT data
  (e.g. +351 phones score ~0.4) may fall below the default 0.5 threshold;
  the regex plug-in remains the authority for those.
"""
from __future__ import annotations

from clinigate.boundary.classifier import Finding, resolve_overlaps

# Presidio entity type -> our boundary label. Anything absent is skipped;
# DATE_TIME and NRP are excluded on purpose (see module docstring).
LABEL_MAP: dict[str, str] = {
    "PERSON": "PERSON",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "IBAN_CODE": "IBAN",
    "CREDIT_CARD": "CREDIT_CARD",
    "LOCATION": "LOCATION",
}

DEFAULT_SCORE_THRESHOLD = 0.5

_SPACY_MODEL = "en_core_web_sm"

# Engine construction loads the spaCy model — seconds of blocking work. The
# gate builds a fresh classifier per request (build_gate), so the cache must
# be MODULE-level, not per-instance, or every cloud-routed turn re-pays it.
_ENGINE = None


def _shared_engine():
    global _ENGINE
    if _ENGINE is None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": _SPACY_MODEL}],
        })
        _ENGINE = AnalyzerEngine(
            nlp_engine=provider.create_engine(),
            supported_languages=["en"],
        )
    return _ENGINE


class PresidioClassifier:
    """NER plug-in: Presidio AnalyzerEngine over spaCy en_core_web_sm."""

    name = "presidio"

    def __init__(self, score_threshold: float = DEFAULT_SCORE_THRESHOLD):
        self.score_threshold = score_threshold
        self._engine = None  # instance override (tests inject fakes here)

    def _get_engine(self):
        if self._engine is None:
            self._engine = _shared_engine()
        return self._engine

    def classify(self, text: str) -> list[Finding]:
        if not text.strip():
            return []  # nothing to find; don't pay for engine construction
        results = self._get_engine().analyze(
            text=text,
            language="en",
            entities=list(LABEL_MAP),
            score_threshold=self.score_threshold,
        )
        findings: list[Finding] = []
        for r in results:
            label = LABEL_MAP.get(r.entity_type)
            if label is None or r.score < self.score_threshold:
                # entities= already curates and score_threshold= already
                # filters, but a swapped-in engine may honor neither.
                continue
            findings.append(Finding(
                label=label,
                start=r.start,
                end=r.end,
                text=text[r.start:r.end],
                classifier=self.name,
                score=r.score,
                validated=False,
            ))
        return resolve_overlaps(findings, text)
