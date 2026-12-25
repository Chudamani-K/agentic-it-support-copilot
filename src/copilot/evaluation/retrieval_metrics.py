"""Ranking metrics for retrieval evaluation (binary relevance, per query, then macro-averaged).

`ranked` is the list of retrieved ids in rank order; `relevant` is the set of ids that count as correct.
All metrics use the first K results. A query with no relevant items has no defined recall/MRR/nDCG: callers
exclude those queries from the averages (the evaluation reports them separately).
"""
from __future__ import annotations

import math
from typing import Hashable, Iterable, Sequence


def _top(ranked: Sequence[Hashable], k: int) -> Sequence[Hashable]:
    if k <= 0:
        raise ValueError("k must be positive")
    return ranked[:k]


def recall_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    rel = set(relevant)
    if not rel:
        raise ValueError("recall is undefined without relevant items")
    return len(rel & set(_top(ranked, k))) / len(rel)


def precision_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    """Fraction of the K result slots that are relevant (denominator is K even if fewer were returned)."""
    rel = set(relevant)
    return sum(1 for r in _top(ranked, k) if r in rel) / k


def hit_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    rel = set(relevant)
    return 1.0 if any(r in rel for r in _top(ranked, k)) else 0.0


def reciprocal_rank(ranked: Sequence[Hashable], relevant: Iterable[Hashable]) -> float:
    rel = set(relevant)
    for position, item in enumerate(ranked, start=1):
        if item in rel:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[Hashable], relevant: Iterable[Hashable], k: int) -> float:
    rel = set(relevant)
    if not rel:
        raise ValueError("nDCG is undefined without relevant items")
    dcg = sum(1.0 / math.log2(pos + 1) for pos, item in enumerate(_top(ranked, k), start=1) if item in rel)
    ideal = sum(1.0 / math.log2(pos + 1) for pos in range(1, min(len(rel), k) + 1))
    return dcg / ideal


def evaluate_query(ranked: Sequence[Hashable], relevant: Iterable[Hashable], ks: Sequence[int] = (1, 3, 5)) -> dict:
    rel = set(relevant)
    out: dict[str, float] = {"mrr": reciprocal_rank(ranked, rel)}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, rel, k)
        out[f"precision@{k}"] = precision_at_k(ranked, rel, k)
        out[f"hit@{k}"] = hit_at_k(ranked, rel, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
    return out


def mean_metrics(per_query: Sequence[dict]) -> dict:
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: sum(q[k] for q in per_query) / len(per_query) for k in keys}
