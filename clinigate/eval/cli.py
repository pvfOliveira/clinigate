"""`clinigate eval` subcommands.

Wired into the root CLI with ``app.add_typer(eval_app, name="eval")``.
Needs a running Ollama (judge + embeddings + generation) and SurrealDB
with the corpus already ingested.
"""
from __future__ import annotations

import asyncio
from typing import Optional

import typer

from clinigate.config import load_config
from clinigate.embedding import generate_embedding
from clinigate.eval.harness import RAGAS_METRICS, run_eval
from clinigate.store import Store

eval_app = typer.Typer(help="RAGAS evaluation over the golden dataset.")


@eval_app.command()
def run(
    dataset: Optional[str] = typer.Option(
        None, "--dataset", help="Path to a golden .jsonl (default: packaged golden v1)."),
    k: int = typer.Option(10, "--k", help="Contexts retrieved per question."),
    config: str = typer.Option("config.toml", "--config"),
):
    """Answer every golden question, judge it, write data/eval/report.json."""
    try:
        cfg = load_config(config)
        store = Store(cfg.surreal)

        async def embedder_fn(query: str) -> list[float]:
            return await generate_embedding(query, cfg, chunk_size=cfg.chunking.chunk_size)

        report = asyncio.run(run_eval(
            cfg, dataset_path=dataset, k=k, store=store, embedder_fn=embedder_fn))

        typer.echo(f"\ndataset: {report['dataset']}   judge: {report['judge_model']}   "
                   f"k={report['k']}   items={len(report['items'])}")
        typer.echo(f"{'metric':<20} {'mean':>7} {'scored':>7} {'skipped':>8}")
        for metric in RAGAS_METRICS:
            agg = report["aggregate"][metric]
            typer.echo(f"{metric:<20} {agg['mean']:>7.3f} {agg['scored']:>7} {agg['skipped']:>8}")
        typer.echo("\nreport: data/eval/report.json")
    except typer.Exit:
        raise
    except Exception as e:
        from clinigate.errors import classify_error
        _, message = classify_error(e)
        typer.echo(f"Error: {message}", err=True)
        raise typer.Exit(code=1)
