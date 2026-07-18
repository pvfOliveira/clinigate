"""GuardedChat: no unguarded prompt can reach an adapter; clean() strips <think>."""
from __future__ import annotations

from types import SimpleNamespace

from portcullis.patterns import generic, pt

from clinigate.boundary import AuditLog, RegexClassifier
from clinigate.boundary.gate import EgressGate
from clinigate.generate import GuardedChat, clean
from clinigate.routing import Route

EMAIL = "ana.silva@example.com"
PII_PROMPT = f"Summarize the record of {EMAIL}, NIF 123456789."


class FakeAdapter:
    """Captures the prompt that actually reaches the provider."""

    def __init__(self):
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str):
        self.prompts.append(prompt)
        return SimpleNamespace(content="ok")


def make_chat(route: Route) -> tuple[GuardedChat, FakeAdapter]:
    adapter = FakeAdapter()
    gate = EgressGate(
        [RegexClassifier([*generic.PATTERNS, *pt.PATTERNS])], AuditLog(None), policy="redact"
    )
    return GuardedChat(adapter, gate, route), adapter


LOCAL_ROUTE = Route(provider="ollama", model="qwen3:8b", egress="local")
CLOUD_ROUTE = Route(provider="anthropic", model="claude-sonnet-5", egress="cloud")


class TestGuardedChat:
    def test_destination_local(self):
        chat, _ = make_chat(LOCAL_ROUTE)
        assert chat.destination == "local"

    def test_destination_cloud_includes_provider(self):
        chat, _ = make_chat(CLOUD_ROUTE)
        assert chat.destination == "cloud:anthropic"

    async def test_cloud_route_adapter_receives_redacted_prompt(self):
        chat, adapter = make_chat(CLOUD_ROUTE)
        response = await chat.ainvoke(PII_PROMPT)
        assert response.content == "ok"
        assert len(adapter.prompts) == 1
        sent = adapter.prompts[0]
        assert EMAIL not in sent
        assert "123456789" not in sent
        assert "[REDACTED:EMAIL]" in sent
        assert "[REDACTED:PT_NIF]" in sent
        assert chat.gate.audit.records[-1].decision == "redact"

    async def test_local_route_adapter_receives_prompt_untouched(self):
        chat, adapter = make_chat(LOCAL_ROUTE)
        await chat.ainvoke(PII_PROMPT)
        assert adapter.prompts == [PII_PROMPT]
        rec = chat.gate.audit.records[-1]
        assert rec.decision == "allow"
        assert rec.n_findings == 0  # local bypass: not even classified

    async def test_cloud_route_clean_prompt_passes_through(self):
        chat, adapter = make_chat(CLOUD_ROUTE)
        prompt = "What is the standard adult paracetamol dose?"
        await chat.ainvoke(prompt)
        assert adapter.prompts == [prompt]
        assert chat.gate.audit.records[-1].decision == "allow"


class TestClean:
    def test_strips_think_block(self):
        assert clean("<think>internal reasoning</think>The answer is 42.") == "The answer is 42."

    def test_strips_multiline_think_block(self):
        text = "<think>line one\nline two\n</think>\nFinal answer."
        assert clean(text) == "Final answer."

    def test_strips_multiple_think_blocks(self):
        text = "<think>a</think>one <think>b</think>two"
        assert clean(text) == "one two"

    def test_plain_text_only_stripped_of_whitespace(self):
        assert clean("  plain answer  ") == "plain answer"

    def test_none_and_empty_return_empty_string(self):
        assert clean(None) == ""
        assert clean("") == ""
