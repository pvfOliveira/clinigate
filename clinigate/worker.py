"""Background worker: claim ingestion jobs and process them sequentially.

The worker owns no persistence logic — it asks the JobQueue for the next job,
reuses ingest_source for the actual work, and records the outcome. Ingestion is
fully local (no egress boundary involvement): extraction, chunking, embedding
and storage all stay on-premise.
"""
from __future__ import annotations

import asyncio
import logging

from clinigate.errors import classify_error, is_transient
from clinigate.ingest import ingest_source
from clinigate.jobs import JobQueue
from clinigate.store import Store

logger = logging.getLogger(__name__)


async def run_worker(config, *, once: bool = False, poll_interval: float = 2.0,
                     queue=None, store=None) -> None:
    queue = queue or JobQueue(config.surreal)
    store = store or Store(config.surreal)
    while True:
        # Queue-level failures (claim/mark) must not kill the daemon: a
        # SurrealDB blip while polling would otherwise crash the worker and
        # strand every queued job. Transient errors back off and continue;
        # anything else still propagates (misconfig should fail loudly).
        try:
            job = await queue.claim_next()
        except Exception as e:
            if is_transient(e):
                logger.warning("claim_next failed (transient): %s; backing off", e)
                await asyncio.sleep(poll_interval)
                continue
            raise
        if job is None:
            if once:
                return
            await asyncio.sleep(poll_interval)
            continue
        try:
            result = await ingest_source(
                job["origin"], store, config, chunk_size=config.chunking.chunk_size)
            await queue.mark_done(job["id"], result.source_id)
            logger.info("job %s done -> %s (created=%s)",
                        job["id"], result.source_id, result.created)
        except Exception as e:  # noqa: BLE001 — one bad job must not stop the loop
            _, message = classify_error(e)
            attempt = job["attempts"] + 1
            try:
                if is_transient(e) and attempt < config.worker.max_attempts:
                    delay = config.worker.retry_base_seconds * (2 ** (attempt - 1))
                    await queue.mark_retry(job["id"], attempt, delay, message)
                    logger.warning("job %s attempt %s failed (transient): %s; retrying in %ss",
                                   job["id"], attempt, message, delay)
                else:
                    await queue.mark_failed(job["id"], message, attempt)
                    logger.warning("job %s failed after %s attempt(s): %s",
                                   job["id"], attempt, message)
            except Exception as mark_err:  # noqa: BLE001
                # The job stays 'running'; `clinigate retry` can requeue it.
                logger.error("could not record outcome for job %s: %s",
                             job["id"], mark_err)
                await asyncio.sleep(poll_interval)
