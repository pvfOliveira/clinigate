"""Tests for clinigate.jobs.JobQueue and clinigate.worker.run_worker.

Unit tier (default, no server needed):
  - JobQueue runs against FakeSurreal, an in-memory simulation of exactly the
    queries JobQueue issues (connection-per-op preserved via a shared state).
  - run_worker runs against a FakeQueue + monkeypatched ingest_source.

Live tier (@pytest.mark.live): spins up a scratch `surreal` process per test
(ported from ragcore's conftest pattern; skips when the binary is absent).
Never touches the config.toml server.
"""
from __future__ import annotations

import asyncio
import shutil
import socket
import subprocess
import time

import pytest
from surrealdb import RecordID

from clinigate import worker as worker_mod
from clinigate.config import Config, ModelRole, SurrealConfig, WorkerConfig
from clinigate.ingest import IngestResult
from clinigate.jobs import JobQueue
from clinigate.store import Store
from clinigate.worker import run_worker

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeDBState:
    """In-memory ingestion_job/source tables shared across FakeSurreal 'connections'."""

    def __init__(self):
        self.now = 1_000.0  # fake epoch seconds; advance to make retries due
        self.sources: list[dict] = []
        self.jobs: dict[str, dict] = {}
        self._seq = 0
        self.conflict_on_claim = False  # simulate losing the claim race once

    def add_source(self, origin: str) -> None:
        self.sources.append({"id": RecordID("source", "s1"), "origin": origin})

    def job(self, job_id: str) -> dict:
        return self.jobs[job_id]

    def execute(self, sql: str, vars: dict) -> list:
        if sql.startswith("SELECT id FROM source WHERE origin"):
            return [{"id": s["id"]} for s in self.sources if s["origin"] == vars["o"]][:1]
        if sql.startswith("SELECT id FROM ingestion_job WHERE origin"):
            hits = [j for j in self.jobs.values()
                    if j["origin"] == vars["o"] and j["status"] in ("queued", "running")]
            return [{"id": j["id"]} for j in hits[:1]]
        if sql.startswith("CREATE ingestion_job"):
            self._seq += 1
            # Alphanumeric id: numeric-string ids get ⟨⟩-escaped by str(RecordID)
            # and would not round-trip through RecordID.parse.
            job = {"id": RecordID("ingestion_job", f"j{self._seq}"), "origin": vars["o"],
                   "status": "queued", "attempts": 0, "error": None, "source_id": None,
                   "next_attempt_at": self.now, "created": self._seq}
            self.jobs[str(job["id"])] = job
            return [dict(job)]
        if sql.startswith("SELECT id, created FROM ingestion_job WHERE status = 'queued'"):
            due = sorted((j for j in self.jobs.values()
                          if j["status"] == "queued" and j["next_attempt_at"] <= self.now),
                         key=lambda j: j["created"])
            return [{"id": j["id"], "created": j["created"]} for j in due[:1]]
        if "SET status = 'running'" in sql:  # claim (guarded)
            if self.conflict_on_claim:
                self.conflict_on_claim = False
                raise RuntimeError("failed transaction: conflict, please retry")
            job = self.jobs[str(vars["rid"])]
            if job["status"] != "queued":
                return []
            job["status"] = "running"
            return [dict(job)]
        if "type::duration($delay)" in sql:  # mark_retry
            job = self.jobs[str(vars["rid"])]
            job.update(status="queued", attempts=vars["attempts"], error=vars["error"],
                       next_attempt_at=self.now + float(vars["delay"].rstrip("s")))
            return [dict(job)]
        if "attempts = 0, error = NONE" in sql:  # requeue (guarded on failed)
            job = self.jobs.get(str(vars["rid"]))
            if job is None or job["status"] != "failed":
                return []
            job.update(status="queued", attempts=0, error=None, next_attempt_at=self.now)
            return [dict(job)]
        if sql.startswith("UPDATE $rid SET"):  # generic _set (mark_done / mark_failed)
            job = self.jobs[str(vars["rid"])]
            job.update({k: v for k, v in vars.items() if k != "rid"})
            return [dict(job)]
        if sql.startswith("SELECT id, origin, status, attempts, source_id, error, created"):
            rows = list(self.jobs.values())
            if "WHERE status = $s" in sql:
                rows = [j for j in rows if j["status"] == vars["s"]]
            rows.sort(key=lambda j: j["created"], reverse=True)
            return [dict(j) for j in rows]
        raise AssertionError(f"FakeSurreal: unhandled query: {sql}")


class FakeSurreal:
    def __init__(self, state: FakeDBState):
        self.state = state

    async def signin(self, creds):
        pass

    async def use(self, ns, db):
        pass

    async def close(self):
        pass

    async def query(self, sql, vars=None):
        return self.state.execute(sql, vars or {})


class FakeQueue:
    """Interface double for JobQueue as seen by run_worker."""

    def __init__(self, jobs):
        self._jobs = list(jobs)
        self.done = []
        self.failed = []
        self.retried = []

    async def claim_next(self):
        return self._jobs.pop(0) if self._jobs else None

    async def mark_done(self, job_id, source_id):
        self.done.append((job_id, source_id))

    async def mark_failed(self, job_id, error, attempts=None):
        self.failed.append((job_id, error, attempts))

    async def mark_retry(self, job_id, attempts, delay_seconds, error):
        self.retried.append((job_id, attempts, delay_seconds, error))


def _config(max_attempts: int = 3) -> Config:
    return Config(
        models={
            "chat": ModelRole(local_provider="ollama", local_model="m"),
            "embedding": ModelRole(local_provider="ollama", local_model="e"),
        },
        worker=WorkerConfig(max_attempts=max_attempts, retry_base_seconds=2),
    )


@pytest.fixture()
def fake_queue_setup():
    state = FakeDBState()
    queue = JobQueue(SurrealConfig())
    queue._connect = lambda: FakeSurreal(state)  # type: ignore[method-assign]
    return state, queue


# ---------------------------------------------------------------------------
# JobQueue unit tests (FakeSurreal, no server)
# ---------------------------------------------------------------------------

async def test_enqueue_creates_queued_job(fake_queue_setup):
    _, queue = fake_queue_setup
    res = await queue.enqueue("/tmp/a.txt")
    assert res.status == "queued"
    assert res.job_id and res.job_id.startswith("ingestion_job:")
    jobs = await queue.list_jobs()
    assert len(jobs) == 1
    assert jobs[0]["origin"] == "/tmp/a.txt" and jobs[0]["status"] == "queued"


async def test_enqueue_dedups_pending_same_origin(fake_queue_setup):
    _, queue = fake_queue_setup
    first = await queue.enqueue("/tmp/a.txt")
    second = await queue.enqueue("/tmp/a.txt")
    assert second.status == "exists"
    assert second.job_id == first.job_id
    assert len(await queue.list_jobs()) == 1


async def test_enqueue_skips_already_ingested_origin(fake_queue_setup):
    state, queue = fake_queue_setup
    state.add_source("/tmp/done.txt")
    res = await queue.enqueue("/tmp/done.txt")
    assert res.status == "already_ingested"
    assert res.job_id is None
    assert await queue.list_jobs() == []


async def test_claim_next_transitions_queued_to_running(fake_queue_setup):
    _, queue = fake_queue_setup
    await queue.enqueue("/tmp/a.txt")
    claimed = await queue.claim_next()
    assert claimed is not None
    assert claimed["origin"] == "/tmp/a.txt" and claimed["attempts"] == 0
    running = await queue.list_jobs(status="running")
    assert len(running) == 1 and running[0]["id"] == claimed["id"]
    assert await queue.claim_next() is None  # nothing left queued


async def test_claim_next_swallows_transaction_conflict(fake_queue_setup):
    state, queue = fake_queue_setup
    await queue.enqueue("/tmp/a.txt")
    state.conflict_on_claim = True
    assert await queue.claim_next() is None  # race loser, not an error
    assert (await queue.claim_next())["origin"] == "/tmp/a.txt"  # still claimable after


async def test_claim_next_respects_next_attempt_at(fake_queue_setup):
    state, queue = fake_queue_setup
    jid = (await queue.enqueue("/tmp/a.txt")).job_id
    await queue.claim_next()  # -> running
    await queue.mark_retry(jid, attempts=1, delay_seconds=300, error="boom")
    assert await queue.claim_next() is None  # backing off, not yet due
    state.now += 301  # backoff elapses
    claimed = await queue.claim_next()
    assert claimed is not None and claimed["attempts"] == 1


async def test_mark_done_and_mark_failed_transitions(fake_queue_setup):
    _, queue = fake_queue_setup
    j1 = (await queue.enqueue("/tmp/a.txt")).job_id
    await queue.claim_next()
    await queue.mark_done(j1, "source:abc")
    done = await queue.list_jobs(status="done")
    assert len(done) == 1 and done[0]["source_id"] == "source:abc"

    j2 = (await queue.enqueue("/tmp/b.txt")).job_id
    await queue.claim_next()
    await queue.mark_failed(j2, "boom", attempts=2)
    failed = await queue.list_jobs(status="failed")
    assert len(failed) == 1 and failed[0]["error"] == "boom" and failed[0]["attempts"] == 2


async def test_mark_retry_increments_attempts_and_schedules_backoff(fake_queue_setup):
    state, queue = fake_queue_setup
    jid = (await queue.enqueue("/tmp/a.txt")).job_id
    await queue.claim_next()
    await queue.mark_retry(jid, attempts=1, delay_seconds=4, error="boom")
    job = state.job(jid)
    assert job["status"] == "queued"
    assert job["attempts"] == 1
    assert job["next_attempt_at"] == state.now + 4


async def test_requeue_resets_failed_job(fake_queue_setup):
    _, queue = fake_queue_setup
    jid = (await queue.enqueue("/tmp/a.txt")).job_id
    await queue.claim_next()
    await queue.mark_failed(jid, "boom", attempts=3)
    assert await queue.requeue(jid) is True
    q = await queue.list_jobs(status="queued")
    assert len(q) == 1 and q[0]["attempts"] == 0
    assert await queue.requeue(jid) is False           # already queued, not failed
    assert await queue.requeue("ingestion_job:nope") is False
    assert await queue.requeue("not-an-id") is False   # malformed -> False, no raise


# ---------------------------------------------------------------------------
# run_worker unit tests (FakeQueue + fake ingest, no server)
# ---------------------------------------------------------------------------

async def test_worker_processes_job_to_done(monkeypatch):
    async def fake_ingest(origin, store, config, chunk_size=400):
        return IngestResult(source_id="source:1", created=True)
    monkeypatch.setattr(worker_mod, "ingest_source", fake_ingest)

    queue = FakeQueue([{"id": "ingestion_job:1", "origin": "/tmp/a.txt", "attempts": 0}])
    await run_worker(_config(), once=True, queue=queue, store=object())

    assert queue.done == [("ingestion_job:1", "source:1")]
    assert queue.failed == [] and queue.retried == []


async def test_worker_transient_failure_retries_with_exponential_backoff(monkeypatch):
    async def boom(origin, store, config, chunk_size=400):
        raise ConnectionError("Connection refused")
    monkeypatch.setattr(worker_mod, "ingest_source", boom)

    queue = FakeQueue([
        {"id": "ingestion_job:1", "origin": "/tmp/a.txt", "attempts": 0},
        {"id": "ingestion_job:2", "origin": "/tmp/b.txt", "attempts": 1},
    ])
    await run_worker(_config(), once=True, queue=queue, store=object())

    assert queue.failed == []
    assert len(queue.retried) == 2
    j1, attempts1, delay1, message = queue.retried[0]
    assert (j1, attempts1, delay1) == ("ingestion_job:1", 1, 2)   # base 2 * 2**0
    assert queue.retried[1][:3] == ("ingestion_job:2", 2, 4)      # base 2 * 2**1
    assert "provider" in message.lower()  # classify_error's friendly message


async def test_worker_transient_at_max_attempts_marks_failed(monkeypatch):
    async def boom(origin, store, config, chunk_size=400):
        raise ConnectionError("Connection refused")
    monkeypatch.setattr(worker_mod, "ingest_source", boom)

    queue = FakeQueue([{"id": "ingestion_job:1", "origin": "/tmp/a.txt", "attempts": 2}])
    await run_worker(_config(max_attempts=3), once=True, queue=queue, store=object())

    assert queue.retried == []
    assert len(queue.failed) == 1
    assert queue.failed[0][0] == "ingestion_job:1" and queue.failed[0][2] == 3


async def test_worker_permanent_failure_marks_failed_immediately(monkeypatch):
    async def boom(origin, store, config, chunk_size=400):
        raise ValueError("No content extracted from /tmp/a.txt")
    monkeypatch.setattr(worker_mod, "ingest_source", boom)

    queue = FakeQueue([{"id": "ingestion_job:1", "origin": "/tmp/a.txt", "attempts": 0}])
    await run_worker(_config(), once=True, queue=queue, store=object())

    assert queue.retried == []
    assert len(queue.failed) == 1 and queue.failed[0][2] == 1


async def test_worker_once_returns_on_empty_queue():
    queue = FakeQueue([])
    await run_worker(_config(), once=True, queue=queue, store=object())
    assert queue.done == [] and queue.failed == [] and queue.retried == []


async def test_worker_end_to_end_over_fake_db(fake_queue_setup, monkeypatch):
    """Full stack minus the server: real JobQueue over FakeSurreal + fake ingest."""
    state, queue = fake_queue_setup

    async def fake_ingest(origin, store, config, chunk_size=400):
        return IngestResult(source_id="source:ok", created=True)
    monkeypatch.setattr(worker_mod, "ingest_source", fake_ingest)

    jid = (await queue.enqueue("/tmp/a.txt")).job_id
    await run_worker(_config(), once=True, queue=queue, store=object())

    job = state.job(jid)
    assert job["status"] == "done" and job["source_id"] == "source:ok"
    assert await queue.claim_next() is None


# ---------------------------------------------------------------------------
# Live tier: scratch SurrealDB per test (skips when `surreal` binary absent)
# ---------------------------------------------------------------------------

def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture()
def surreal_url(tmp_path):
    if shutil.which("surreal") is None:
        pytest.skip("surreal binary not installed")
    port = _free_port()
    proc = subprocess.Popen(
        ["surreal", "start", "--user", "root", "--pass", "root",
         f"rocksdb:{tmp_path}/db", "--bind", f"127.0.0.1:{port}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("SurrealDB did not start")
        yield f"ws://127.0.0.1:{port}/rpc"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture()
async def live_setup(surreal_url):
    surreal = SurrealConfig(url=surreal_url, namespace="clinigate", database="clinigate",
                            user="root", password="root")
    store = Store(surreal)
    await store.init_schema()  # also creates ingestion_job
    config = _config()
    config.surreal = surreal
    return config, JobQueue(surreal), store


@pytest.mark.live
class TestLiveQueue:
    async def test_claim_next_is_race_safe(self, live_setup):
        # The queue's central invariant: two workers claiming concurrently must yield
        # exactly one claim (the guarded UPDATE makes the race loser return None).
        _, queue, _ = live_setup
        await queue.enqueue("/tmp/a.txt")
        a, b = await asyncio.gather(queue.claim_next(), queue.claim_next())
        claimed = [r for r in (a, b) if r is not None]
        assert len(claimed) == 1
        assert claimed[0]["origin"] == "/tmp/a.txt"
        assert await queue.claim_next() is None

    async def test_worker_transient_failure_requeues_in_live_db(self, live_setup, monkeypatch):
        config, queue, store = live_setup
        await queue.enqueue("/tmp/a.txt")

        async def boom(origin, store, config, chunk_size=400):
            raise ConnectionError("Connection refused")
        monkeypatch.setattr(worker_mod, "ingest_source", boom)

        await run_worker(config, once=True, queue=queue, store=store)

        # Transient failure requeued the job: attempts bumped to 1, and a future
        # next_attempt_at means it is not immediately claimable again.
        queued = await queue.list_jobs(status="queued")
        assert len(queued) == 1 and queued[0]["attempts"] == 1
        assert await queue.claim_next() is None  # backing off, not yet due
