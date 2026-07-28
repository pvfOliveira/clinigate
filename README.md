# clinigate

[![CI](https://github.com/pvfOliveira/clinigate/actions/workflows/ci.yml/badge.svg)](https://github.com/pvfOliveira/clinigate/actions/workflows/ci.yml)

**Local-first, PII-aware RAG for a small-clinic scenario, with a controlled
egress boundary.** Everything — extraction, embeddings, retrieval, generation —
runs on-premise by default (Ollama + SurrealDB). A cloud model is a *tested
alternative*, not the default: any payload routed off-machine first passes a
pluggable PII classification boundary that redacts (or blocks) and writes an
append-only audit log of every egress decision.

This is a clinic-shaped system built from scratch to force real healthcare
constraints, seeded from [ragcore](https://github.com/pvfOliveira/ragcore)
(same author) and built around one thesis: **the interesting problem in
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
  validation: NIF mod-11, IBAN mod-97, Luhn, Cartão de Cidadão check digit)
  and `presidio` (local NER — catches names, which regex honestly cannot;
  `pip install -e ".[presidio]"` + the spaCy model, see pyproject).
- **Redact-at-egress** — span-based, classifier-agnostic; the original text
  never leaves. Policy `block` aborts the call instead.
- **Audit log** — JSONL, append-only, records **every** decision (allow AND
  redact AND block) with label counts and a hash prefix — never the PII.

## What the boundary does

The classify → redact path needs no database and no services — it is pure
code, so you can see the product in one command. This transcript is a real
run from this checkout:

```console
$ uv run clinigate boundary check "Patient maria@example.com, NIF 123456789"
EMAIL           [8:25]  maria@example.com  (classifier=regex, confidence=0.8)
PT_NIF          [31:40]  123456789  (classifier=regex, confidence=1.0)

Egress payload:
Patient [REDACTED:EMAIL], NIF [REDACTED:PT_NIF]
```

That same run appended exactly one line to `data/audit.jsonl` — here it is,
verbatim:

```json
{"ts": "2026-07-28T10:27:30.076287+00:00", "channel": "chat", "destination": "cloud:check", "decision": "redact", "labels": ["EMAIL", "PT_NIF"], "n_findings": 2, "sha256_16": "b6830121cd1c5fb2", "chars_in": 40, "chars_out": 47, "fail_open": false, "incident": null, "n_dropped_low_confidence": 0, "tokenizer": null, "synthesizer": null}
```

That audit line **is** the product: decision, labels, counts, span arithmetic
and a hash prefix answer "what left the machine, when, and why" — without the
log itself becoming a second copy of the PII. The RAG pipeline around it is
the clinic scenario; the decision record is what would survive an inspection.

The boundary itself now lives in
[portcullis](https://github.com/pvfOliveira/portcullis), the standalone
egress-gate library I extracted from this code — clinigate is its reference
consumer.

## Quickstart

```bash
brew install surrealdb/tap/surreal ollama
ollama pull qwen3:8b && ollama pull nomic-embed-text
surreal start --user root --pass root rocksdb:./data/db &

uv venv && uv pip install -e ".[dev]"
cp config.example.toml config.toml && cp .env.example .env

uv run clinigate init
uv run clinigate ingest samples/clinic_handbook.md
uv run clinigate ask "What is the cancellation policy?"
uv run clinigate boundary check "Patient maria@example.com, NIF 123456789"
uv run clinigate boundary audit
uv run clinigate serve   # web UI (streaming chat) on http://127.0.0.1:8080

# incremental ingestion via the job queue
uv run clinigate ingest new-doc.md --async && uv run clinigate worker --once && uv run clinigate jobs

# RAGAS eval over the golden set (local judge)
uv pip install -e ".[eval]" && uv run clinigate eval run
```

## Deploy

Two flavors, mirroring dev and cluster:

```bash
# Compose (dev): SurrealDB container + app container, Ollama stays on the host
docker compose up --build

# Helm on k3d (local k8s): app + SurrealDB StatefulSet, Ollama on the host GPU
docker build -t clinigate:0.1.0 .
k3d cluster create clinigate
k3d image import clinigate:0.1.0 -c clinigate
helm install clinigate deploy/helm/clinigate
kubectl port-forward svc/clinigate 8080:8080
```

## Honesty table

| Claim | Status |
|---|---|
| Local-first pipeline end-to-end (Ollama + SurrealDB) | ✅ working |
| Deterministic PII boundary: classify → redact/block → audit | ✅ working |
| Checksum-gated matches (NIF / IBAN / Luhn / CC check digit) | ✅ working, unit-tested |
| Presidio NER plug-in (names) | ✅ working (en_core_web_sm; PT phones stay the regex plug-in's job — sm scores them 0.4) |
| Streaming (SSE) | ✅ working — web UI + `/chat/stream`, chunk-safe `<think>` filtering |
| Incremental ingestion (job queue + worker, retry/backoff) | ✅ working |
| RAGAS eval on a golden set (faithfulness / answer relevancy / context precision / context recall) | ✅ harness + 8-item golden set, local Ollama judge |
| Helm chart on k3d | ✅ deployed and exercised live (ingest + streaming chat inside the cluster) |
| API-egress mode (cloud route) | ✅ gated + audited by construction and under test; live cloud call not yet exercised (no API key on the dev host) |
| Semantic / LLM-judge guardrails | ❌ declared gap — deterministic + NER only, on purpose |
| Auth / multi-tenancy / tokenization-FPE | ❌ out of scope — the job of dedicated data-protection platforms |

## Design notes

- Plain Python pipeline, no agent framework: a privacy product's trust story
  is easier to audit when the path from question to egress is one page of code.
- The store keeps PII **raw on purpose** — the machine is the trust boundary;
  the gate controls what *leaves*, not what is stored on-premise.
- NIFs in the 9x range are not matched: without context they are
  indistinguishable from PT mobile numbers (documented false-positive trade-off).
