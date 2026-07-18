"""Streaming path: ThinkFilter chunk-safety, GuardedChat.astream gating,
chat_turn_stream event protocol, and the web SSE endpoint."""
from __future__ import annotations

import json

from portcullis.patterns import generic, pt

from clinigate.boundary import AuditLog, RegexClassifier
from clinigate.boundary.gate import EgressGate
from clinigate.generate import GuardedChat, ThinkFilter
from clinigate.routing import Route


def run_filter(deltas: list[str]) -> str:
    f = ThinkFilter()
    out = "".join(f.feed(d) for d in deltas)
    return out + f.flush()


class TestThinkFilter:
    def test_passthrough_no_tags(self):
        assert run_filter(["hello ", "world"]) == "hello world"

    def test_drops_think_block_single_delta(self):
        assert run_filter(["<think>reasoning</think>answer"]) == "answer"

    def test_drops_think_block_split_across_deltas(self):
        # Tag boundaries split mid-tag — the regression case a naive regex misses.
        assert run_filter(["<thi", "nk>secret reason", "ing</thi", "nk>ans", "wer"]) == "answer"

    def test_multiple_think_blocks(self):
        assert run_filter(["<think>a</think>one<think>b</think> two"]) == "one two"

    def test_leading_whitespace_after_think_stripped(self):
        assert run_filter(["<think>x</think>", "\n\n", "answer"]) == "answer"

    def test_unclosed_think_drops_tail(self):
        assert run_filter(["visible <think>never closed"]) == "visible "

    def test_angle_bracket_content_not_a_tag_survives(self):
        assert run_filter(["a < b and <thinker> is a word"]) == "a < b and <thinker> is a word"


class FakeStreamAdapter:
    """Captures the prompt given to astream and yields canned deltas."""

    def __init__(self, deltas: list[str]):
        self.deltas = deltas
        self.prompts: list[str] = []

    async def astream(self, prompt: str):
        self.prompts.append(prompt)
        for d in self.deltas:
            yield d


PII_PROMPT = "Summarize for maria.exemplo@example.com the plan"


class TestGuardedChatStream:
    async def test_cloud_route_streams_guarded_prompt(self):
        adapter = FakeStreamAdapter(["<think>x</think>", "hi ", "there"])
        gate = EgressGate([RegexClassifier([*generic.PATTERNS, *pt.PATTERNS])], AuditLog(), policy="redact")
        chat = GuardedChat(adapter, gate, Route("anthropic", "m", "cloud"))
        out = "".join([d async for d in chat.astream(PII_PROMPT)])
        assert out == "hi there"
        assert len(adapter.prompts) == 1
        assert "maria.exemplo@example.com" not in adapter.prompts[0]
        assert "[REDACTED:EMAIL]" in adapter.prompts[0]
        assert gate.audit.records[-1].decision == "redact"

    async def test_local_route_prompt_untouched(self):
        adapter = FakeStreamAdapter(["ok"])
        gate = EgressGate([RegexClassifier([*generic.PATTERNS, *pt.PATTERNS])], AuditLog(), policy="redact")
        chat = GuardedChat(adapter, gate, Route("ollama", "m", "local"))
        out = "".join([d async for d in chat.astream(PII_PROMPT)])
        assert out == "ok"
        assert adapter.prompts == [PII_PROMPT]
        assert gate.audit.records[-1].decision == "allow"


class FakeSessionStore:
    def __init__(self):
        self.messages: list[tuple] = []

    async def get_history(self, session_id, limit=None):
        return []

    async def add_message(self, session_id, role, content, citations=None):
        self.messages.append((role, content, citations))


class FakeStore:
    async def vector_search(self, vec, k=10):
        return [{"id": "c1", "source": "src:1", "content": "the policy text"}]

    async def text_search(self, q, k=10):
        return [{"id": "c1", "source": "src:1", "content": "the policy text"}]


async def fake_embedder(q):
    return [0.1, 0.2]


class TestChatTurnStream:
    async def test_event_protocol_and_persistence(self, monkeypatch):
        from clinigate import chat as chat_mod
        from clinigate.config import BoundaryConfig, ChatConfig, Config, ModelRole

        adapter = FakeStreamAdapter(["<think>r</think>", "ans", "wer"])
        monkeypatch.setattr(
            chat_mod, "build_guarded_chat",
            lambda config, content="", force_cloud=False, gate=None: GuardedChat(
                adapter,
                gate or EgressGate([RegexClassifier([*generic.PATTERNS, *pt.PATTERNS])], AuditLog()),
                Route("ollama", "m", "local"),
            ),
        )
        cfg = Config(
            models={"chat": ModelRole(local_provider="ollama", local_model="m"),
                    "embedding": ModelRole(local_provider="ollama", local_model="e")},
            chat=ChatConfig(), boundary=BoundaryConfig(audit_path=None),
        )
        ss = FakeSessionStore()
        events = [e async for e in chat_mod.chat_turn_stream(
            ss, FakeStore(), cfg, "s:1", "question?", fake_embedder)]
        deltas = [e for e in events if e["type"] == "delta"]
        assert "".join(d["text"] for d in deltas) == "answer"
        assert events[-1] == {"type": "done", "citations": ["src:1"]}
        assert ss.messages[0] == ("user", "question?", None)
        assert ss.messages[1][0] == "assistant"
        assert ss.messages[1][1] == "answer"


class TestWebSSE:
    async def test_stream_endpoint_emits_sse_events(self, monkeypatch):
        import httpx

        from clinigate.config import BoundaryConfig, Config, ModelRole
        from clinigate.web import app as web_mod

        async def fake_stream(ss, store, cfg, sid, message, embed):
            yield {"type": "delta", "text": "hel"}
            yield {"type": "delta", "text": "lo"}
            yield {"type": "done", "citations": ["src:1"]}

        monkeypatch.setattr(web_mod, "chat_turn_stream", fake_stream)
        cfg = Config(
            models={"chat": ModelRole(local_provider="ollama", local_model="m"),
                    "embedding": ModelRole(local_provider="ollama", local_model="e")},
            boundary=BoundaryConfig(audit_path=None),
        )
        app = web_mod.create_app(cfg)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            async with client.stream(
                "POST", "/api/sessions/s:1/chat/stream", json={"message": "hi"}
            ) as r:
                assert r.status_code == 200
                assert r.headers["content-type"].startswith("text/event-stream")
                body = "".join([chunk async for chunk in r.aiter_text()])
        events = [json.loads(line[6:]) for line in body.split("\n\n") if line.startswith("data: ")]
        assert [e["type"] for e in events] == ["delta", "delta", "done"]
        assert events[-1]["citations"] == ["src:1"]
