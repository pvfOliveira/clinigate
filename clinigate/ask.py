"""One-shot Q&A over the corpus: retrieve -> guarded generate (plain async).

Deliberately a straight pipeline — no agent framework, no graph runtime.
A privacy product's trust story is easier to tell (and audit) when the
path from question to egress is a single page of Python.
"""
from __future__ import annotations

from clinigate.boundary.gate import EgressGate
from clinigate.generate import build_guarded_chat, clean, render
from clinigate.retrieve import hybrid_search


async def answer_question(
    question: str, store, config, embedder_fn,
    force_cloud: bool = False, gate: EgressGate | None = None, k: int = 10,
) -> dict:
    """Answer from the corpus. Returns {"answer", "citations"}."""
    chunks = await hybrid_search(store, embedder_fn, question, k=k)
    prompt = render("ask_answer", {"question": question, "chunks": chunks})
    chat = build_guarded_chat(config, content=prompt, force_cloud=force_cloud, gate=gate)
    msg = await chat.ainvoke(prompt)
    answer = clean(msg.content)
    citations = sorted({c["source"] for c in chunks})
    return {"answer": answer, "citations": citations}
