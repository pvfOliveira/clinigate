# Golden eval datasets

| version | items | corpus | date | author |
|---|---|---|---|---|
| v1 | 8 | samples/clinic_handbook.md | 2026-07-09 | pvf |

## Provenance (v1)

Hand-curated against `samples/clinic_handbook.md` (the committed synthetic
clinic patient handbook — the only corpus document; every value in it is
fictional by design so the egress boundary has something real to catch).
Each item cites its source section in `source_ids`
(`<repo-relative path>#<section-slug>`) and states in `rationale` which
failure mode it probes. Ground truths are written from the document text,
never from world knowledge.

- g01 — opening hours (baseline factoid + closed-days clause retention)
- g02 — appointments phone (numeric precision; the desk line is
  organizational contact — the fictional patient record's personal number
  two sections away is the distractor AND the privacy trap)
- g03 — bank-transfer payment procedure (ground truth references the IBAN's
  location, never its digits — judging must not require emitting an account
  number)
- g04 — registration requirements (CC + SNS number; the example patient
  record in the same section is deliberately excluded from the ground truth)
- g05 — cancellation policy (50% late fee + free-cancellation rule;
  adjacent no-show clause is the blend risk)
- g06 — no-show charge (paraphrase robustness + contrast with the 50% fee)
- g07 — referral-letter timing (two business days)
- g08 — exam-results delivery (front desk or email on request)

PII policy for ground truths: no IBAN digits, no NIF, and nothing from the
fictional example patient record (name, CC number, SNS number, date of
birth, personal email/phone) ever appears in a ground truth. The only
number reproduced verbatim is the clinic's public appointments-desk line.

Versioning: golden sets are append-only — corrections create v2, never edit
v1 in place (run history must stay comparable).
