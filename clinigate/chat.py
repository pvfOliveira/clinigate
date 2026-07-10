"""Multi-turn chat over the corpus: history-aware RAG (plain async).

Both LLM calls in a turn — query reformulation and answering — carry user
history and retrieved clinic text, so BOTH go through the guarded chat.
"""
from __future__ import annotations

from clinigate.boundary.gate import EgressGate, build_gate
from clinigate.generate import build_guarded_chat, clean, render
from clinigate.retrieve import hybrid_search


async def chat_turn(
    session_store, store, config, session_id: str, message: str, embedder_fn,
    force_cloud: bool = False, gate: EgressGate | None = None,
) -> dict:
    gate = gate if gate is not None else build_gate(config)
    history = await session_store.get_history(session_id, limit=config.chat.history_window)

    if history:
        chat = build_guarded_chat(config, content=message, force_cloud=force_cloud, gate=gate)
        rmsg = await chat.ainvoke(render("chat_reformulate",
                                         {"history": history, "message": message}))
        query = clean(rmsg.content) or message
    else:
        query = message

    chunks = await hybrid_search(store, embedder_fn, query, k=10)
    prompt = render("chat_answer", {"history": history, "chunks": chunks, "message": message})
    chat = build_guarded_chat(config, content=prompt, force_cloud=force_cloud, gate=gate)
    amsg = await chat.ainvoke(prompt)
    answer = clean(amsg.content)
    citations = sorted({c["source"] for c in chunks})

    await session_store.add_message(session_id, "user", message)
    await session_store.add_message(session_id, "assistant", answer, citations)
    return {"answer": answer, "citations": citations}


async def chat_turn_stream(
    session_store, store, config, session_id: str, message: str, embedder_fn,
    force_cloud: bool = False, gate: EgressGate | None = None,
):
    """Streaming chat turn: yields {"type": "delta", "text"} events followed by
    one {"type": "done", "citations"}. Persists the turn after the stream ends,
    same as chat_turn. Reformulation stays a blocking call (it's short)."""
    gate = gate if gate is not None else build_gate(config)
    history = await session_store.get_history(session_id, limit=config.chat.history_window)

    if history:
        chat = build_guarded_chat(config, content=message, force_cloud=force_cloud, gate=gate)
        rmsg = await chat.ainvoke(render("chat_reformulate",
                                         {"history": history, "message": message}))
        query = clean(rmsg.content) or message
    else:
        query = message

    chunks = await hybrid_search(store, embedder_fn, query, k=10)
    prompt = render("chat_answer", {"history": history, "chunks": chunks, "message": message})
    chat = build_guarded_chat(config, content=prompt, force_cloud=force_cloud, gate=gate)
    # Persist the user's message BEFORE streaming: a client disconnect
    # mid-stream cancels this generator, and the turn must not vanish from
    # history entirely. The assistant reply still only persists on completion.
    await session_store.add_message(session_id, "user", message)
    parts: list[str] = []
    async for delta in chat.astream(prompt):
        parts.append(delta)
        yield {"type": "delta", "text": delta}
    answer = "".join(parts).strip()
    citations = sorted({c["source"] for c in chunks})

    await session_store.add_message(session_id, "assistant", answer, citations)
    yield {"type": "done", "citations": citations}
