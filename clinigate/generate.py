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
        guarded = self.gate.guard(prompt, self.destination)
        return await self._adapter.ainvoke(guarded)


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
