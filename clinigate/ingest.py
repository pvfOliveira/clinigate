"""Synchronous ingestion: extract -> chunk -> embed -> store.

Ingestion never crosses the trust boundary: extraction, chunking, embedding
and storage all run locally (embedding model is Ollama). PII therefore lands
in the local store RAW by design — the boundary controls what LEAVES, not
what is stored on-premise.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from content_core import extract_content

from clinigate.chunking import chunk_text
from clinigate.embedding import generate_embeddings

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    source_id: str
    created: bool  # False => skipped because this origin was already ingested


async def _extract(path_or_url: str) -> dict:
    """Extract content to markdown via content-core. Returns title/content/origin."""
    is_url = path_or_url.startswith("http://") or path_or_url.startswith("https://")
    request: dict = {"output_format": "markdown"}
    if is_url:
        request["url"] = path_or_url
    else:
        request["file_path"] = path_or_url
    state = await extract_content(request)
    content = getattr(state, "content", "") or ""
    title = getattr(state, "title", None) or path_or_url
    return {"title": title, "content": content, "origin": path_or_url}


async def ingest_source(
    path_or_url: str, store, config, chunk_size: int = 400,
    content: str | None = None, title: str | None = None,
) -> IngestResult:
    existing = await store.find_source_id_by_origin(path_or_url)
    if existing:
        return IngestResult(source_id=existing, created=False)
    if content is None:
        extracted = await _extract(path_or_url)
        content = extracted["content"]
        title = title or extracted["title"]
    else:
        title = title or path_or_url
    if not content.strip():
        raise ValueError(f"No content extracted from {path_or_url}")
    source_id = await store.create_source(
        title=title, full_text=content, origin=path_or_url,
    )
    chunks = chunk_text(content, chunk_size=chunk_size, file_path=path_or_url)
    if not chunks:
        raise ValueError(f"Content from {path_or_url} produced no chunks to embed")
    vectors = await generate_embeddings(chunks, config)
    rows = [
        {"order": i, "content": c, "embedding": v}
        for i, (c, v) in enumerate(zip(chunks, vectors))
    ]
    await store.add_embeddings(source_id, rows)
    return IngestResult(source_id=source_id, created=True)
