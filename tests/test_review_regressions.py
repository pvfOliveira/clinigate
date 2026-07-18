"""Targeted tests from the adversarial review's test-coverage lens: each one
pins an invariant a plausible regression would otherwise break silently."""
from __future__ import annotations

import json

from portcullis.patterns import generic, pt

from clinigate.boundary import AuditLog, Finding, RegexClassifier
from clinigate.boundary.gate import EgressGate
from clinigate.config import BoundaryConfig, ChatConfig, Config, ModelRole
from clinigate.errors import EgressBlockedError, StoreError
from clinigate.generate import GuardedChat
from clinigate.routing import Route


def _config() -> Config:
    return Config(
        models={"chat": ModelRole(local_provider="ollama", local_model="m"),
                "embedding": ModelRole(local_provider="ollama", local_model="e")},
        chat=ChatConfig(), boundary=BoundaryConfig(audit_path=None),
    )


class NameOnlyClassifier:
    """Second plug-in: flags the literal 'Maria Silva' (stand-in for NER)."""

    name = "fake-ner"

    def classify(self, text: str) -> list[Finding]:
        needle = "Maria Silva"
        idx = text.find(needle)
        if idx == -1:
            return []
        return [Finding(label="PERSON", start=idx, end=idx + len(needle),
                        classifier=self.name, confidence=0.9)]


class TestMultiClassifierGate:
    def test_findings_from_every_classifier_survive_aggregation(self):
        # Regression guard: gate.inspect() must EXTEND across classifiers —
        # `findings = clf.classify(text)` (assignment) would keep only the
        # last classifier's findings and un-redact the rest.
        gate = EgressGate(
            [RegexClassifier([*generic.PATTERNS, *pt.PATTERNS]), NameOnlyClassifier()],
            AuditLog(),
        )
        text = "Maria Silva, NIF 123456789, thanks"
        labels = {f.label for f in gate.inspect(text)}
        assert labels == {"PERSON", "PT_NIF"}
        out = gate.guard(text, "cloud:test")
        assert "Maria Silva" not in out
        assert "123456789" not in out


class FailingDB:
    """AsyncSurreal stand-in whose query always raises a non-conflict error."""

    async def signin(self, *_):
        return None

    async def use(self, *_):
        return None

    async def query(self, *_a, **_k):
        raise RuntimeError("boom: not a conflict")

    async def close(self):
        return None


class TestClaimNextPropagates:
    async def test_non_conflict_error_raises_store_error(self, monkeypatch):
        # Regression guard: only transaction-conflict messages may be
        # swallowed as a lost race; an unconditional `return None` would turn
        # a dead DB into a silent 'empty queue' forever.
        from clinigate.jobs import JobQueue
        queue = JobQueue.__new__(JobQueue)
        monkeypatch.setattr(queue, "_connect", lambda: FailingDB(), raising=False)
        try:
            await queue.claim_next()
        except StoreError:
            pass
        else:
            raise AssertionError("claim_next swallowed a non-conflict DB error")


class RecordingAdapter:
    def __init__(self):
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str):
        self.prompts.append(prompt)

        class R:
            content = "standalone query" if len(self.prompts) == 1 else "the answer"
        return R()


class HistorySessionStore:
    def __init__(self):
        self.messages = []

    async def get_history(self, session_id, limit=None):
        return [{"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"}]

    async def add_message(self, session_id, role, content, citations=None):
        self.messages.append((role, content))


class OneChunkStore:
    async def vector_search(self, vec, k=10):
        return [{"id": "c1", "source": "src:1", "content": "chunk"}]

    async def text_search(self, q, k=10):
        return [{"id": "c1", "source": "src:1", "content": "chunk"}]


async def _embed(q):
    return [0.1]


class TestReformulationBranchGuarded:
    async def test_both_llm_calls_pass_the_gate_with_history(self, monkeypatch):
        # Regression guard: with non-empty history the reformulation call is
        # the FIRST egress — it carries user history and must be gated too.
        from clinigate import chat as chat_mod
        adapter = RecordingAdapter()
        # chat_turn builds the real gate itself (build_gate on the config);
        # the lambda receives it via its `gate` param and must use it.
        monkeypatch.setattr(
            chat_mod, "build_guarded_chat",
            lambda config, content="", force_cloud=False, gate=None:
                GuardedChat(adapter, gate, Route("anthropic", "m", "cloud")),
        )
        ss = HistorySessionStore()
        result = await chat_mod.chat_turn(
            ss, OneChunkStore(), _config(), "s:1",
            "My NIF is 123456789, what now?", _embed)
        assert len(adapter.prompts) == 2  # reformulate + answer
        for prompt in adapter.prompts:
            assert "123456789" not in prompt
            assert "[REDACTED:PT_NIF]" in prompt
        assert result["answer"] == "the answer"


class TestSSEMidStreamError:
    async def test_error_mid_stream_emits_error_event_not_silence(self, monkeypatch):
        # Regression guard: EgressBlockedError under policy=block fires AFTER
        # the 200 header — the client must get a {'type':'error'} event, not
        # a stream that just ends.
        import httpx

        from clinigate.web import app as web_mod

        async def exploding_stream(ss, store, cfg, sid, message, embed):
            yield {"type": "delta", "text": "par"}
            raise EgressBlockedError("Egress to cloud:test blocked: found {'PT_NIF': 1}.")

        monkeypatch.setattr(web_mod, "chat_turn_stream", exploding_stream)
        app = web_mod.create_app(_config())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            async with client.stream(
                "POST", "/api/sessions/s:1/chat/stream", json={"message": "hi"}
            ) as r:
                body = "".join([c async for c in r.aiter_text()])
        events = [json.loads(x[6:]) for x in body.split("\n\n") if x.startswith("data: ")]
        assert [e["type"] for e in events] == ["delta", "error"]
        assert "blocked" in events[-1]["detail"].lower()
