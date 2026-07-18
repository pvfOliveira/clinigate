"""Guarded LLM access: every chat-model call in clinigate goes through here.

build_guarded_chat() resolves the route (local vs cloud), then wraps the
provider adapter so the FULL outbound prompt — question, history, retrieved
chunks — passes the EgressGate before it can leave the machine. There is no
unguarded path to a chat model in this codebase.
"""
from __future__ import annotations

import re
from pathlib import Path

from ai_prompter import Prompter

from clinigate.boundary.gate import EgressGate, build_gate
from clinigate.config import Config
from clinigate.providers import build_chat_model
from clinigate.routing import Route, select_route

_PROMPT_DIR = str(Path(__file__).parent / "prompts")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def render(template: str, data: dict) -> str:
    return Prompter(prompt_template=template, prompt_dir=_PROMPT_DIR).render(data=data)


def clean(text: str) -> str:
    """Strip reasoning tags local thinking models (qwen3) emit."""
    return _THINK_RE.sub("", text or "").strip()


class ThinkFilter:
    """Chunk-safe <think> stripper for streams.

    Deltas can split a tag across chunks, so a regex over single deltas can't
    work; this holds back the longest possible partial tag and drops
    everything between <think> and </think>. Leading whitespace before the
    first visible character is also dropped (mirrors clean())."""

    _OPEN, _CLOSE = "<think>", "</think>"

    def __init__(self):
        self._buf = ""
        self._in_think = False
        self._started = False

    def _emit(self, text: str) -> str:
        if not self._started:
            text = text.lstrip()
            if text:
                self._started = True
        return text

    def feed(self, delta: str) -> str:
        self._buf += delta
        out = ""
        while True:
            if self._in_think:
                idx = self._buf.find(self._CLOSE)
                if idx == -1:
                    # Keep only a tail that could still be a partial close tag.
                    self._buf = self._buf[-(len(self._CLOSE) - 1):]
                    return out
                self._buf = self._buf[idx + len(self._CLOSE):]
                self._in_think = False
            else:
                idx = self._buf.find(self._OPEN)
                if idx == -1:
                    hold = len(self._OPEN) - 1
                    if len(self._buf) > hold:
                        out += self._emit(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    return out
                out += self._emit(self._buf[:idx])
                self._buf = self._buf[idx + len(self._OPEN):]
                self._in_think = True

    def flush(self) -> str:
        out = "" if self._in_think else self._emit(self._buf)
        self._buf = ""
        self._in_think = False
        return out


class GuardedChat:
    """A chat adapter that cannot send an unguarded prompt."""

    def __init__(self, adapter, gate: EgressGate, route: Route):
        self._adapter = adapter
        self.gate = gate
        self.route = route

    @property
    def destination(self) -> str:
        if self.route.egress == "local":
            return "local"
        return f"cloud:{self.route.provider}"

    async def ainvoke(self, prompt: str):
        guarded = await self.gate.aguard(prompt, self.destination)
        return await self._adapter.ainvoke(guarded)

    async def astream(self, prompt: str):
        """Yield cleaned answer deltas. The gate guards the OUTBOUND prompt
        once, before the first byte streams; <think> blocks are filtered."""
        guarded = await self.gate.aguard(prompt, self.destination)
        think = ThinkFilter()
        async for delta in self._adapter.astream(guarded):
            visible = think.feed(delta)
            if visible:
                yield visible
        tail = think.flush()
        if tail:
            yield tail


def build_guarded_chat(
    config: Config, content: str = "", force_cloud: bool = False,
    gate: EgressGate | None = None,
) -> GuardedChat:
    """Resolve the chat route for `content` and wrap it in the egress gate.

    Pass an existing `gate` to share one audit trail across calls in a turn.
    """
    route = select_route(config, "chat", content=content, force_cloud=force_cloud)
    adapter = build_chat_model(route.provider, route.model)
    return GuardedChat(adapter, gate if gate is not None else build_gate(config), route)
