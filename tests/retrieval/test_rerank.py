import pytest

from copilot.retrieval.fusion import rrf_fuse
from copilot.retrieval.rerank import rerank
from test_fusion import cand


class Fixed:
    model_name = "fixed"

    def __init__(self, scores):
        self.scores = scores

    def score(self, query, texts):
        return self.scores[: len(texts)]


def fused(n):
    return rrf_fuse({"dense": [cand(i, dense=i) for i in range(1, n + 1)]})


def test_reorders_by_score_descending_and_sets_ranks():
    out = rerank(Fixed([0.1, 5.0, 2.0]), "q", fused(3))
    assert [c.chunk_id for c in out] == ["c2", "c3", "c1"]
    assert [c.rerank_rank for c in out] == [1, 2, 3] and out[0].rerank_score == 5.0


def test_ties_keep_fused_order():
    out = rerank(Fixed([1.0, 1.0, 1.0]), "q", fused(3))
    assert [c.chunk_id for c in out] == ["c1", "c2", "c3"]


def test_top_n_and_empty():
    assert len(rerank(Fixed([3, 2, 1]), "q", fused(3), top_n=2)) == 2
    assert rerank(Fixed([]), "q", []) == []


def test_wrong_score_count_is_an_error():
    class Bad:
        model_name = "bad"
        def score(self, q, t): return [1.0]
    with pytest.raises(RuntimeError):
        rerank(Bad(), "q", fused(3))
