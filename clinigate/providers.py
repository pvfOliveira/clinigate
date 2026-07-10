"""Thin wrappers over esperanto's AIFactory.

esperanto exposes a unified factory; for local models we target Ollama's
endpoint (set OLLAMA_API_BASE in the environment).
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx
from esperanto import AIFactory


def _ollama_base() -> str:
    return (
        os.getenv("OLLAMA_BASE_URL")
        or os.getenv("OLLAMA_API_BASE")
        or "http://localhost:11434"
    ).rstrip("/")


class _ChatAdapter:
    """Minimal chat wrapper exposing ``async ainvoke(prompt) -> obj.content``
    and ``astream(prompt) -> deltas``.

    Backed by esperanto's native ``achat_complete``. Streaming caveat:
    esperanto 2.24 issues a plain ``httpx.post`` even with ``stream=True``,
    which buffers the WHOLE response before yielding chunks (verified:
    time-to-first-chunk == total time). So for the Ollama provider astream
    talks NDJSON to ``/api/chat`` directly; other providers fall back to
    esperanto's buffered generator (correct output, no early deltas).
    """

    def __init__(self, model: Any, provider: str, model_name: str):
        self._model = model
        self._provider = provider
        self._model_name = model_name

    async def ainvoke(self, prompt: str):
        return await self._model.achat_complete([{"role": "user", "content": prompt}])

    async def astream(self, prompt: str):
        """Yield response text deltas (str) as the provider streams them."""
        if self._provider == "ollama":
            payload = {
                "model": self._model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
                # Thinking models (qwen3) otherwise reason for many seconds
                # before the first visible token — a streaming UI must start
                # rendering immediately. Ollama ignores the flag for models
                # without thinking support; the blocking path keeps thinking.
                "think": False,
            }
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{_ollama_base()}/api/chat", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        delta = data.get("message", {}).get("content", "")
                        if delta:
                            yield delta
                        if data.get("done"):
                            break
            return
        gen = await self._model.achat_complete(
            [{"role": "user", "content": prompt}], stream=True
        )
        async for chunk in gen:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta


def build_chat_model(provider: str, model: str, **cfg: Any):
    """Return a chat model exposing ``ainvoke`` + ``astream``."""
    llm = AIFactory.create_language(model_name=model, provider=provider, config=cfg)
    return _ChatAdapter(llm, provider, model)


def build_embedding_model(provider: str, model: str, **cfg: Any):
    """Return an esperanto embedding model (exposes async .aembed(list[str]))."""
    return AIFactory.create_embedding(model_name=model, provider=provider, config=cfg)
