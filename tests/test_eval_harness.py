"""run_eval with stubbed judge/store/embedder/answer fn (offline; no Ollama,
no SurrealDB, no ragas imports — the real judge is never constructed)."""
from __future__ import annotations

import json

import pytest

from clinigate.eval.harness import RAGAS_METRICS, run_eval

# --- fakes -----------------------------------------------------------------

CHUNKS = [
    {"id": f"chunk:{i}", "content": f"context text {i}", "source": "samples/clinic_handbook.md"}
    for i in range(3)
]


class FakeStore:
    async def vector_search(self, query_vec, k=10):
        return CHUNKS[:k]

    async def text_search(self, query, k=10):
        return CHUNKS[:k]


async def fake_embedder(query: str) -> list[float]:
    return [0.1, 0.2, 0.3]


async def fake_answer(question, store, config, embedder_fn) -> dict:
    return {"answer": f"answer to: {question}", "citations": ["samples/clinic_handbook.md"]}


class FakeJudge:
    """Deterministic sync judge; None means 'unparseable response' (skipped)."""

    model = "fake/judge"

    def __init__(self, scores: dict):
        self._scores = scores  # {(metric, question_id_suffix): float | None}
        self.calls = []

    def score(self, metric, record):
        self.calls.append((metric, record["question"]))
        return self._scores[(metric, record["question"])]


GOLDEN_LINES = [
    {"id": "t01", "question": "q one?", "ground_truth": "gt one",
     "source_ids": ["samples/clinic_handbook.md#opening-hours"],
     "rationale": "r1", "author": "pvf", "date": "2026-07-09"},
    {"id": "t02", "question": "q two?", "ground_truth": "gt two",
     "source_ids": ["samples/clinic_handbook.md#contacts"],
     "rationale": "r2", "author": "pvf", "date": "2026-07-09"},
]


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in GOLDEN_LINES) + "\n")
    return path


def full_scores(overrides: dict | None = None):
    """1.0 for every (metric, question) unless overridden."""
    scores = {(m, g["question"]): 1.0 for m in RAGAS_METRICS for g in GOLDEN_LINES}
    scores.update(overrides or {})
    return scores


# --- tests -------------------------------------------------------------------

async def test_report_has_per_item_records_and_correct_means(dataset, tmp_path):
    judge = FakeJudge(full_scores({
        ("faithfulness", "q one?"): 0.5,
        ("faithfulness", "q two?"): 1.0,
        ("answer_relevancy", "q one?"): None,   # unparseable -> skipped
        ("answer_relevancy", "q two?"): 0.8,
        ("context_recall", "q one?"): 0.2,
        ("context_recall", "q two?"): 0.4,
    }))
    report_path = tmp_path / "out" / "report.json"

    report = await run_eval(
        config=object(), dataset_path=dataset, k=2,
        judge=judge, store=FakeStore(), embedder_fn=fake_embedder,
        answer_fn=fake_answer, report_path=report_path,
    )

    # file written, identical to the returned dict
    assert report_path.exists()
    assert json.loads(report_path.read_text()) == report

    # header
    assert report["dataset"] == str(dataset)
    assert report["judge_model"] == "fake/judge"
    assert report["k"] == 2

    # per-item records
    assert [item["id"] for item in report["items"]] == ["t01", "t02"]
    first = report["items"][0]
    assert first["question"] == "q one?"
    assert first["answer"] == "answer to: q one?"
    assert first["ground_truth"] == "gt one"
    assert first["n_contexts"] == 2  # k=2 capped the 3 fake chunks
    assert set(first["scores"]) == set(RAGAS_METRICS)
    assert first["scores"]["answer_relevancy"] is None  # skipped is visible per item

    # aggregate means over SCORED items only, with skip accounting
    agg = report["aggregate"]
    assert agg["faithfulness"] == {"mean": 0.75, "scored": 2, "skipped": 0}
    assert agg["answer_relevancy"] == {"mean": 0.8, "scored": 1, "skipped": 1}
    assert agg["context_precision"] == {"mean": 1.0, "scored": 2, "skipped": 0}
    assert agg["context_recall"]["mean"] == pytest.approx(0.3)
    assert agg["context_recall"]["scored"] == 2

    # every metric was judged for every item
    assert len(judge.calls) == len(RAGAS_METRICS) * 2


async def test_async_judge_is_supported(dataset, tmp_path):
    class AsyncJudge:
        model = "fake/async-judge"

        async def score(self, metric, record):
            return 0.5

    report = await run_eval(
        config=object(), dataset_path=dataset,
        judge=AsyncJudge(), store=FakeStore(), embedder_fn=fake_embedder,
        answer_fn=fake_answer, report_path=tmp_path / "report.json",
    )
    assert all(report["aggregate"][m] == {"mean": 0.5, "scored": 2, "skipped": 0}
               for m in RAGAS_METRICS)


async def test_all_unparseable_for_a_metric_raises(dataset, tmp_path):
    judge = FakeJudge(full_scores({
        ("context_recall", "q one?"): None,
        ("context_recall", "q two?"): None,
    }))
    with pytest.raises(RuntimeError, match="context_recall"):
        await run_eval(
            config=object(), dataset_path=dataset,
            judge=judge, store=FakeStore(), embedder_fn=fake_embedder,
            answer_fn=fake_answer, report_path=tmp_path / "report.json",
        )
    assert not (tmp_path / "report.json").exists()  # no partial report


async def test_default_report_path_is_data_eval_report_json(dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    await run_eval(
        config=object(), dataset_path=dataset,
        judge=FakeJudge(full_scores()), store=FakeStore(),
        embedder_fn=fake_embedder, answer_fn=fake_answer,
    )
    default = tmp_path / "data" / "eval" / "report.json"
    assert default.exists()
    assert json.loads(default.read_text())["k"] == 10  # default k


async def test_malformed_dataset_rejected_before_any_judging(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "question": "q?"}\n')
    judge = FakeJudge({})
    with pytest.raises(ValueError, match=r"bad\.jsonl:1 missing fields"):
        await run_eval(
            config=object(), dataset_path=bad,
            judge=judge, store=FakeStore(), embedder_fn=fake_embedder,
            answer_fn=fake_answer, report_path=tmp_path / "report.json",
        )
    assert judge.calls == []
