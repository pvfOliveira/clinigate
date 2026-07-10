"""RAGAS evaluation harness: the plan's 2x2 over generation and retrieval.

Metrics (all judged by a local Ollama model via litellm):

- generation:  ``faithfulness``      — is the answer supported by the contexts?
               ``answer_relevancy``  — does the answer address the question?
- retrieval:   ``context_precision`` — are the retrieved contexts relevant?
               ``context_recall``    — do the contexts cover the ground truth?

For each golden item ``run_eval`` retrieves contexts with ``hybrid_search``,
generates the answer via ``answer_question`` (LOCAL route — eval never sends
corpus text to the cloud), then scores the four metrics.

Report shape (written to ``data/eval/report.json``, relative to the cwd)::

    {
      "dataset":     "<path to the .jsonl that was evaluated>",
      "judge_model": "ollama/qwen2.5:7b-instruct",
      "k":           10,
      "items": [
        {"id": "g01", "question": "...", "answer": "...", "ground_truth": "...",
         "n_contexts": 4,
         "scores": {"faithfulness": 1.0, "answer_relevancy": null, ...}}
      ],
      "aggregate": {
        "faithfulness": {"mean": 0.87, "scored": 8, "skipped": 0},
        ...
      }
    }

A per-item score of ``null`` means the judge's response for that measurement
was unparseable; such measurements are SKIPPED in the aggregate mean (never
fabricated as 0.0) and counted in ``skipped``. If *no* item could be scored
for a metric, that is an eval failure and ``run_eval`` raises.

The judge interface is a single method ``judge.score(metric, record) ->
float | None`` (sync or async), where ``record`` is ``{question, answer,
contexts, ground_truth}``. Tests inject a deterministic stub judge; the real
:class:`_OllamaJudge` keeps the heavy ragas/litellm imports lazy.
"""
from __future__ import annotations

import inspect
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Awaitable, Callable

from clinigate.eval.golden import load_golden, load_golden_file
from clinigate.retrieve import hybrid_search

logger = logging.getLogger(__name__)

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

#: litellm model id of the local judge. Override via ``run_eval(judge_model=...)``.
#: The Ollama endpoint comes from ``OLLAMA_API_BASE`` (default http://localhost:11434).
DEFAULT_JUDGE_MODEL = "ollama/qwen2.5:7b-instruct"

_DEFAULT_REPORT_PATH = Path("data") / "eval" / "report.json"


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


class _OllamaJudge:
    """Real LLM judge: ragas metrics over a local Ollama model via litellm.

    Ragas metrics run through a ``LangchainLLMWrapper`` over ``ChatLiteLLM``
    pointed at ``ollama/<model>``. Heavy imports happen in ``__init__`` so
    they stay out of the offline (stubbed) test path.

    Note: ragas 0.4 moved its top-level metric singletons behind the new
    instructor-based ``ragas.metrics.collections`` API, which rejects
    langchain wrappers. The class-based metrics still accept
    ``LangchainLLMWrapper``, so we build instances from the metric classes.
    """

    def __init__(self, config: Any, judge_model: str | None = None):
        import litellm
        from langchain_community.chat_models import ChatLiteLLM
        from langchain_community.embeddings import OllamaEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        # Ragas' answer_relevancy asks the judge for several question variants
        # via the OpenAI-style ``n`` sampling param, which Ollama rejects.
        # Let litellm silently drop params the backend can't honour.
        litellm.drop_params = True

        self.model = judge_model or DEFAULT_JUDGE_MODEL
        api_base = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434")

        self._llm = LangchainLLMWrapper(ChatLiteLLM(model=self.model, api_base=api_base))
        # answer_relevancy embeds its generated question variants to compare
        # against the original, so it needs an embeddings model too. Reuse the
        # configured local embedding model (e.g. nomic-embed-text).
        embed_role = config.models["embedding"]
        self._embeddings = LangchainEmbeddingsWrapper(
            OllamaEmbeddings(model=embed_role.local_model, base_url=api_base)
        )

    def _metric(self, name: str):
        from ragas.metrics._answer_relevance import AnswerRelevancy
        from ragas.metrics._context_precision import ContextPrecision
        from ragas.metrics._context_recall import ContextRecall
        from ragas.metrics._faithfulness import Faithfulness

        cls = {
            "faithfulness": Faithfulness,
            "answer_relevancy": AnswerRelevancy,
            "context_precision": ContextPrecision,
            "context_recall": ContextRecall,
        }[name]
        metric = cls(llm=self._llm)
        if hasattr(metric, "embeddings"):
            metric.embeddings = self._embeddings
        return metric

    async def score(self, metric: str, record: dict) -> float | None:
        """One measurement; unparseable judge output -> None (skipped, warned)."""
        from ragas import SingleTurnSample

        sample = SingleTurnSample(
            user_input=record["question"],
            response=record["answer"],
            retrieved_contexts=list(record["contexts"]),
            reference=record.get("ground_truth"),
        )
        try:
            value = float(await self._metric(metric).single_turn_ascore(sample))
        except Exception as e:
            logger.warning("judge response unscorable for %s; skipping one measurement: %s",
                           metric, e)
            return None
        if math.isnan(value):
            logger.warning("judge returned NaN for %s; skipping one measurement", metric)
            return None
        return value


async def _judge_score(judge: Any, metric: str, record: dict) -> float | None:
    """Call ``judge.score`` whether it is sync (test stubs) or async (real judge)."""
    result = judge.score(metric, record)
    if inspect.isawaitable(result):
        result = await result
    return result


def _aggregate(items: list[dict]) -> dict[str, dict]:
    """Per-metric mean over the items that were actually scored.

    ``None`` scores (unparseable judge responses) are skipped — the mean is
    taken over the scored items, never fabricated as 0.0. If no item at all
    could be scored for a metric, that's an eval failure and we raise.
    """
    out: dict[str, dict] = {}
    for metric in RAGAS_METRICS:
        vals = [item["scores"][metric] for item in items]
        scored = [float(v) for v in vals if v is not None]
        skipped = len(vals) - len(scored)
        if skipped:
            logger.warning("%s: skipped %d/%d items with unscorable judge responses",
                           metric, skipped, len(vals))
        if not scored:
            raise RuntimeError(f"all {len(vals)} judge calls unparseable for {metric}")
        out[metric] = {"mean": _mean(scored), "scored": len(scored), "skipped": skipped}
    return out


async def run_eval(
    config: Any,
    dataset_path: str | Path | None = None,
    k: int = 10,
    *,
    judge: Any = None,
    judge_model: str | None = None,
    store: Any = None,
    embedder_fn: Callable[[str], Awaitable[list[float]]] | None = None,
    answer_fn: Callable[..., Awaitable[dict]] | None = None,
    report_path: str | Path | None = None,
) -> dict:
    """Evaluate the RAG pipeline over a golden dataset and write the report.

    Defaults to the packaged golden v1 dataset, a real ``Store`` +
    ``generate_embedding`` embedder, the local ``answer_question`` route, and
    the Ollama-backed :class:`_OllamaJudge` (model ``judge_model`` or
    :data:`DEFAULT_JUDGE_MODEL`). Every collaborator is injectable for
    offline tests. Returns the report dict (shape in the module docstring).
    """
    if dataset_path is not None:
        dataset_path = Path(dataset_path)
        dataset = load_golden_file(dataset_path)
    else:
        from clinigate.eval.golden import GOLDEN_DIR
        dataset_path = GOLDEN_DIR / "v1.jsonl"
        dataset = load_golden("v1")

    if store is None:
        from clinigate.store import Store
        store = Store(config.surreal)

    if embedder_fn is None:
        from clinigate.embedding import generate_embedding

        async def embedder_fn(query: str) -> list[float]:
            return await generate_embedding(query, config, chunk_size=config.chunking.chunk_size)

    if answer_fn is None:
        from clinigate.ask import answer_question

        async def answer_fn(question, store, config, embedder_fn):
            # Same k as the judged contexts — the answer must be generated
            # from the exact context set the metrics score it against.
            return await answer_question(question, store, config, embedder_fn, k=k)

    if judge is None:
        judge = _OllamaJudge(config, judge_model=judge_model)

    items: list[dict] = []
    for golden in dataset:
        question = golden["question"]
        chunks = await hybrid_search(store, embedder_fn, question, k=k)
        contexts = [c["content"] for c in chunks]
        result = await answer_fn(question, store, config, embedder_fn)
        record = {
            "question": question,
            "answer": result["answer"],
            "contexts": contexts,
            "ground_truth": golden.get("ground_truth", ""),
        }
        scores = {m: await _judge_score(judge, m, record) for m in RAGAS_METRICS}
        items.append({
            "id": golden["id"],
            "question": question,
            "answer": record["answer"],
            "ground_truth": record["ground_truth"],
            "n_contexts": len(contexts),
            "scores": scores,
        })

    report = {
        "dataset": str(dataset_path),
        "judge_model": getattr(judge, "model", judge_model or DEFAULT_JUDGE_MODEL),
        "k": k,
        "items": items,
        "aggregate": _aggregate(items),
    }

    out = Path(report_path) if report_path is not None else _DEFAULT_REPORT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("eval report written to %s", out)
    return report
