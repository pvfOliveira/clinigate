"""clinigate CLI: local-first clinic RAG with a controlled egress boundary."""
from __future__ import annotations

import asyncio
import json
from typing import Optional

import typer

from clinigate.config import load_config
from clinigate.embedding import generate_embedding
from clinigate.eval.cli import eval_app
from clinigate.ingest import ingest_source
from clinigate.retrieve import hybrid_search
from clinigate.store import Store

app = typer.Typer(help="clinigate — local-first, PII-aware clinic RAG")
boundary_app = typer.Typer(help="Inspect the egress boundary: classify, redact, audit.")
sessions_app = typer.Typer(help="Manage chat sessions.")
app.add_typer(boundary_app, name="boundary")
app.add_typer(sessions_app, name="sessions")
app.add_typer(eval_app, name="eval")

_state = {"config_path": "config.toml"}


@app.callback()
def _main(config: str = typer.Option("config.toml", "--config")):
    from dotenv import load_dotenv
    load_dotenv()
    _state["config_path"] = config


def _load():
    cfg = load_config(_state["config_path"])
    return cfg, Store(cfg.surreal)


def _fail(exc: Exception):
    from clinigate.errors import classify_error
    _, message = classify_error(exc)
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


def _embedder(cfg):
    async def fn(query: str):
        return await generate_embedding(query, cfg, chunk_size=cfg.chunking.chunk_size)
    return fn


@app.command()
def init():
    """Create the SurrealDB schema."""
    try:
        cfg, store = _load()
        asyncio.run(store.init_schema())
        typer.echo("Schema initialized.")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def ingest(
    source: str,
    title: Optional[str] = typer.Option(None, "--title"),
    async_: bool = typer.Option(False, "--async", help="Enqueue for the worker instead of ingesting now (--title is ignored; the worker re-extracts it)."),
):
    """Ingest a local file or URL into the corpus."""
    try:
        cfg, store = _load()
        if async_:
            from clinigate.jobs import JobQueue
            res = asyncio.run(JobQueue(cfg.surreal).enqueue(source))
            if res.status == "queued":
                typer.echo(f"Queued {source} -> {res.job_id}  (run `clinigate worker`)")
            elif res.status == "exists":
                typer.echo(f"Already pending: {res.job_id}")
            else:
                typer.echo("Skipped (already ingested).")
            return
        result = asyncio.run(ingest_source(
            source, store, cfg, chunk_size=cfg.chunking.chunk_size, title=title))
        if result.created:
            typer.echo(f"Ingested {source} -> {result.source_id}")
        else:
            typer.echo(f"Skipped (already ingested): {result.source_id}")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def worker(
    once: bool = typer.Option(False, "--once", help="Drain due jobs, then exit."),
    poll_interval: float = typer.Option(2.0, "--poll-interval", help="Seconds between empty polls."),
):
    """Run the ingestion worker (Ctrl-C to stop)."""
    try:
        from clinigate.worker import run_worker
        cfg, _ = _load()
        asyncio.run(run_worker(cfg, once=once, poll_interval=poll_interval))
    except KeyboardInterrupt:
        typer.echo("\nWorker stopped.")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def jobs(status: Optional[str] = typer.Option(
        None, "--status", help="Filter: queued|running|done|failed.")):
    """List ingestion jobs."""
    try:
        from clinigate.jobs import JobQueue
        cfg, _ = _load()
        rows = asyncio.run(JobQueue(cfg.surreal).list_jobs(status=status))
        if not rows:
            typer.echo("No jobs.")
        for j in rows:
            detail = j["source_id"] or j["error"] or ""
            typer.echo(f"{j['id']}  [{j['status']}, attempts={j['attempts']}]  {j['origin']}  {detail}")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def retry(job_id: str):
    """Requeue a failed job — or a 'running' one orphaned by a killed worker."""
    try:
        from clinigate.jobs import JobQueue
        cfg, _ = _load()
        requeued = asyncio.run(JobQueue(cfg.surreal).requeue(job_id))
        typer.echo("Requeued." if requeued
                   else "Not found (only 'failed' or 'running' jobs can be retried).")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command("list")
def list_sources():
    """List ingested sources."""
    try:
        _, store = _load()
        for s in asyncio.run(store.list_sources()):
            typer.echo(f"{s['id']}  [{s['chunks']} chunks]  {s['title']}  ({s['origin']})")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def remove(source_id: str):
    """Delete a source and its chunks."""
    try:
        _, store = _load()
        deleted = asyncio.run(store.delete_source(source_id))
        typer.echo("Deleted." if deleted else "Not found.")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def search(query: str, k: int = typer.Option(5, "--k")):
    """Hybrid search (vector + BM25) without generation."""
    try:
        cfg, store = _load()
        hits = asyncio.run(hybrid_search(store, _embedder(cfg), query, k=k))
        for h in hits:
            snippet = h["content"][:120].replace("\n", " ")
            typer.echo(f"{h['score']:.4f}  [{h['source']}]  {snippet}")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def ask(
    question: str,
    force_cloud: bool = typer.Option(False, "--cloud", help="Force the cloud route (egress is gated)."),
):
    """Ask one question over the corpus."""
    try:
        from clinigate.ask import answer_question
        cfg, store = _load()
        result = asyncio.run(answer_question(
            question, store, cfg, _embedder(cfg), force_cloud=force_cloud))
        typer.echo(result["answer"])
        if result["citations"]:
            typer.echo("\nSources: " + ", ".join(result["citations"]))
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def chat(
    session: Optional[str] = typer.Option(None, "--session", help="Resume an existing session id."),
    force_cloud: bool = typer.Option(False, "--cloud"),
):
    """Interactive chat REPL (Ctrl-D to exit)."""
    try:
        from clinigate.chat import chat_turn
        from clinigate.sessions import SessionStore
        cfg, store = _load()
        ss = SessionStore(cfg.surreal)
        sid = session or asyncio.run(ss.create_session())
        typer.echo(f"Session {sid} — Ctrl-D to exit.")
        while True:
            try:
                message = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo("\nBye.")
                break
            if not message:
                continue
            try:
                result = asyncio.run(chat_turn(
                    ss, store, cfg, sid, message, _embedder(cfg), force_cloud=force_cloud))
                typer.echo(result["answer"])
            except Exception as e:
                from clinigate.errors import classify_error
                _, msg = classify_error(e)
                typer.echo(f"Error: {msg}", err=True)
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@sessions_app.command("list")
def sessions_list():
    """List chat sessions."""
    try:
        from clinigate.sessions import SessionStore
        cfg, _ = _load()
        for s in asyncio.run(SessionStore(cfg.surreal).list_sessions()):
            typer.echo(f"{s['id']}  [{s['messages']} msgs]  {s['title'] or '(untitled)'}")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@sessions_app.command("delete")
def sessions_delete(session_id: str):
    """Delete a session and its messages."""
    try:
        from clinigate.sessions import SessionStore
        cfg, _ = _load()
        deleted = asyncio.run(SessionStore(cfg.surreal).delete_session(session_id))
        typer.echo("Deleted." if deleted else "Not found.")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@boundary_app.command("check")
def boundary_check(
    text: str,
    policy: Optional[str] = typer.Option(None, "--policy", help="Override config policy (redact|block)."),
):
    """Classify + redact a text as if it were leaving for the cloud (audited)."""
    try:
        from clinigate.boundary.gate import build_gate
        from clinigate.errors import EgressBlockedError
        cfg, _ = _load()
        if policy:
            cfg.boundary.policy = policy
        gate = build_gate(cfg)
        findings = gate.inspect(text)
        for f in findings:
            typer.echo(f"{f.label:<15} [{f.start}:{f.end}]  {f.text}  "
                       f"(classifier={f.classifier}, validated={f.validated})")
        if not findings:
            typer.echo("No findings.")
        try:
            typer.echo("\nEgress payload:\n" + gate.guard(text, "cloud:check"))
        except EgressBlockedError as e:
            typer.echo(f"\nBLOCKED: {e}")
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@boundary_app.command("audit")
def boundary_audit(last: int = typer.Option(20, "--last")):
    """Show the tail of the egress audit log."""
    try:
        from clinigate.boundary.audit import load_audit
        cfg, _ = _load()
        records = load_audit(cfg.boundary.audit_path, last=last)
        if not records:
            typer.echo("Audit log is empty.")
        for r in records:
            typer.echo(json.dumps(r.model_dump()))
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


@app.command()
def serve(host: str = typer.Option("127.0.0.1", "--host"),
          port: int = typer.Option(8080, "--port")):
    """Run the web UI (local only, no auth)."""
    try:
        import uvicorn

        from clinigate.web.app import create_app
        cfg, _ = _load()
        typer.echo(f"clinigate web UI on http://{host}:{port}  (local only, no auth)")
        uvicorn.run(create_app(cfg), host=host, port=port)
    except typer.Exit:
        raise
    except Exception as e:
        _fail(e)


if __name__ == "__main__":
    app()
