# clinigate

**Local-first, PII-aware RAG for a small clinic, with a controlled egress
boundary.** Everything — extraction, embeddings, retrieval, generation — runs
on-premise by default (Ollama + SurrealDB). A cloud model is a *tested
alternative*, not the default: any payload routed off-machine first passes a
pluggable PII classification boundary that redacts (or blocks) and writes an
append-only audit log of every egress decision.

This is a ground-up rebuild of a clinic-shaped RAG assistant scenario for a small
clinic, seeded from [ragcore](https://github.com/pvfOliveira/ragcore)
(same author) and rebuilt around one thesis: **the interesting problem in
healthcare RAG isn't retrieval — it's controlling what crosses the trust
boundary.**

## How it works

```
documents ──ingest──> SurrealDB (vectors + BM25, on-premise, PII stored raw by design)
                          │
question ──retrieve──> hybrid search (RRF: cosine + BM25)
                          │
                    ┌── route: local? ──────────> Ollama (trusted, audited "allow")
prompt ─────────────┤
                    └── route: cloud? ─> EgressGate ─> redact/block + audit ─> API
```

- **`ClassifierProtocol`** — classifiers are plug-ins (structural typing, no
  inheritance). Shipped: `regex` (deterministic patterns + checksum
  validation: NIF mod-11, IBAN mod-97, Luhn, Cartão de Cidadão check digit).
  Next: `presidio` (NER — catches names, which regex honestly cannot).
- **Redact-at-egress** — span-based, classifier-agnostic; the original text
  never leaves. Policy `block` aborts the call instead.
- **Audit log** — JSONL, append-only, records **every** decision (allow AND
  redact AND block) with label counts and a hash prefix — never the PII.

## Quickstart

```bash
brew install surrealdb/tap/surreal ollama
ollama pull qwen3:8b && ollama pull nomic-embed-text
surreal start --user root --pass root rocksdb:./data/db &

uv venv && uv pip install -e ".[dev]"
cp config.example.toml config.toml && cp .env.example .env

clinigate init
clinigate ingest samples/clinic_handbook.md
clinigate ask "What is the cancellation policy?"
clinigate boundary check "Patient maria@example.com, NIF 123456789"
clinigate boundary audit
clinigate serve   # web UI on http://127.0.0.1:8080
```

## Honesty table

| Claim | Status |
|---|---|
| Local-first pipeline end-to-end (Ollama + SurrealDB) | ✅ working |
| Deterministic PII boundary: classify → redact/block → audit | ✅ working |
| Checksum-gated matches (NIF / IBAN / Luhn / CC check digit) | ✅ working, unit-tested |
| Presidio NER plug-in (names) | 🔜 planned |
| API-egress mode (cloud route, redaction enforced live) | 🔜 planned |
| Streaming (SSE) | 🔜 planned |
| RAGAS eval on a golden set | 🔜 planned |
| Helm chart on k3d | 🔜 planned |
| Semantic / LLM-judge guardrails | ❌ declared gap — deterministic + NER only, on purpose |
| Auth / multi-tenancy / tokenization-FPE | ❌ out of scope |

## Design notes

- Plain Python pipeline, no agent framework: a privacy product's trust story
  is easier to audit when the path from question to egress is one page of code.
- The store keeps PII **raw on purpose** — the machine is the trust boundary;
  the gate controls what *leaves*, not what is stored on-premise.
- NIFs in the 9x range are not matched: without context they are
  indistinguishable from PT mobile numbers (documented false-positive trade-off).
