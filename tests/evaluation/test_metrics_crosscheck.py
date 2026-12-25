"""Independent re-implementation of every metric (different formulation) compared with the production code on
random rankings. If the two ever disagree one of them is wrong."""
import math
import random

import pytest

from copilot.evaluation.retrieval_metrics import evaluate_query


def naive(ranked, relevant, k):
    rel = set(relevant)
    top = ranked[:k]
    hits = [1 if d in rel else 0 for d in top]
    recall = sum(hits) / len(rel)
    precision = sum(hits) / k
    gains = hits + [0] * (k - len(hits))
    dcg = sum(g / math.log(i + 2, 2) for i, g in enumerate(gains))
    ideal_hits = [1] * min(len(rel), k) + [0] * (k - min(len(rel), k))
    idcg = sum(g / math.log(i + 2, 2) for i, g in enumerate(ideal_hits))
    rr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)
    return recall, precision, dcg / idcg, rr, float(any(hits))


@pytest.mark.parametrize("seed", range(40))
def test_metrics_match_an_independent_implementation(seed):
    rng = random.Random(seed)
    universe = [f"c{i}" for i in range(30)]
    relevant = set(rng.sample(universe, rng.randint(1, 4)))
    ranked = rng.sample(universe, rng.randint(0, 12))
    m = evaluate_query(ranked, relevant, (1, 3, 5))
    for k in (1, 3, 5):
        recall, precision, ndcg, rr, hit = naive(ranked, relevant, k)
        assert m[f"recall@{k}"] == pytest.approx(recall)
        assert m[f"precision@{k}"] == pytest.approx(precision)
        assert m[f"ndcg@{k}"] == pytest.approx(ndcg)
        assert m[f"hit@{k}"] == hit
    assert m["mrr"] == pytest.approx(rr)
