"""RRF fusion math and hybrid_search wiring (fake async store + embedder)."""
from __future__ import annotations

import pytest

from clinigate.retrieve import hybrid_search, reciprocal_rank_fusion


class TestReciprocalRankFusion:
    def test_known_input_order_and_scores(self):
        vector = [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]
        text = [{"id": "b", "text": "B"}, {"id": "c", "text": "C"}]
        fused = reciprocal_rank_fusion([vector, text], key="id", k=60)

        assert [item["id"] for item in fused] == ["b", "a", "c"]
        assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)  # b: rank 2 + rank 1
        assert fused[1]["score"] == pytest.approx(1 / 61)           # a: rank 1
        assert fused[2]["score"] == pytest.approx(1 / 62)           # c: rank 2

    def test_item_fields_preserved(self):
        fused = reciprocal_rank_fusion([[{"id": 1, "text": "hello", "meta": {"page": 3}}]])
        assert fused[0]["text"] == "hello"
        assert fused[0]["meta"] == {"page": 3}
        assert "score" in fused[0]

    def test_original_items_not_mutated(self):
        item = {"id": 1}
        reciprocal_rank_fusion([[item]])
        assert item == {"id": 1}  # merged copy gets the score, not the input

    def test_single_list_keeps_order(self):
        results = [{"id": i} for i in range(3)]
        fused = reciprocal_rank_fusion([results])
        assert [item["id"] for item in fused] == [0, 1, 2]

    def test_consensus_beats_single_list_top_rank(self):
        # An item ranked 2nd in BOTH lists outscores one ranked 1st in only one.
        both = [{"id": "top-a"}, {"id": "consensus"}], [{"id": "top-b"}, {"id": "consensus"}]
        fused = reciprocal_rank_fusion(list(both))
        assert fused[0]["id"] == "consensus"

    def test_empty_input(self):
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

    def test_custom_key(self):
        fused = reciprocal_rank_fusion([[{"doc": "x"}], [{"doc": "x"}]], key="doc")
        assert len(fused) == 1
        assert fused[0]["doc"] == "x"


class FakeStore:
    def __init__(self, vector_results, text_results):
        self._vector_results = vector_results
        self._text_results = text_results
        self.vector_calls: list[tuple] = []
        self.text_calls: list[tuple] = []

    async def vector_search(self, query_vec, k):
        self.vector_calls.append((query_vec, k))
        return self._vector_results

    async def text_search(self, query, k):
        self.text_calls.append((query, k))
        return self._text_results


class TestHybridSearch:
    async def test_fuses_vector_and_text_results(self):
        store = FakeStore(
            vector_results=[{"id": "v1"}, {"id": "shared"}],
            text_results=[{"id": "shared"}, {"id": "t2"}],
        )
        embedded: list[str] = []

        async def embedder(query):
            embedded.append(query)
            return [0.1, 0.2, 0.3]

        results = await hybrid_search(store, embedder, "dose de paracetamol", k=10)

        assert embedded == ["dose de paracetamol"]
        assert store.vector_calls == [([0.1, 0.2, 0.3], 10)]
        assert store.text_calls == [("dose de paracetamol", 10)]
        # "shared" appears in both rankings -> fused to the top.
        assert [r["id"] for r in results] == ["shared", "v1", "t2"]

    async def test_truncates_to_k(self):
        store = FakeStore(
            vector_results=[{"id": f"v{i}"} for i in range(5)],
            text_results=[{"id": f"t{i}"} for i in range(5)],
        )

        async def embedder(query):
            return [0.0]

        results = await hybrid_search(store, embedder, "q", k=3)
        assert len(results) == 3
