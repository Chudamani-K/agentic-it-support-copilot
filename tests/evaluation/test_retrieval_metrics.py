import math

import pytest

from copilot.evaluation.retrieval_metrics import (evaluate_query, hit_at_k, mean_metrics, ndcg_at_k, precision_at_k,
                                                  recall_at_k, reciprocal_rank)


def test_recall():
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 3) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 1) == 0.0
    assert recall_at_k([], {"x"}, 5) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 3)


def test_precision_uses_k_as_denominator():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 3) == pytest.approx(2 / 3)
    assert precision_at_k(["a"], {"a"}, 5) == pytest.approx(1 / 5)       # fewer results than K are not rewarded
    assert precision_at_k(["x", "a"], {"a"}, 1) == 0.0


def test_mrr_and_hit():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    assert reciprocal_rank(["a", "b"], {"a", "b"}) == 1.0
    assert hit_at_k(["x", "a"], {"a"}, 1) == 0.0 and hit_at_k(["x", "a"], {"a"}, 2) == 1.0


def test_ndcg_known_values():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(1 / math.log2(3))
    # one relevant at rank 1 of 3 relevant, K=3: dcg=1, ideal=1+1/log2(3)+1/2
    assert ndcg_at_k(["a", "x", "y"], {"a", "b", "c"}, 3) == pytest.approx(1 / (1 + 1 / math.log2(3) + 0.5))
    assert ndcg_at_k(["x"], {"a"}, 3) == 0.0
    assert 0.0 <= ndcg_at_k(["b", "x", "a"], {"a", "b"}, 3) <= 1.0


def test_ranking_order_matters_for_ndcg_not_recall():
    good, bad = ["a", "x", "y"], ["x", "y", "a"]
    assert recall_at_k(good, {"a"}, 3) == recall_at_k(bad, {"a"}, 3)
    assert ndcg_at_k(good, {"a"}, 3) > ndcg_at_k(bad, {"a"}, 3)


def test_evaluate_and_mean():
    q1 = evaluate_query(["a", "b"], {"a"})
    q2 = evaluate_query(["x", "a"], {"a"})
    m = mean_metrics([q1, q2])
    assert m["mrr"] == pytest.approx(0.75) and m["recall@1"] == 0.5 and m["recall@3"] == 1.0
    assert set(q1) >= {"mrr", "recall@1", "precision@3", "ndcg@5", "hit@5"}


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)
