"""Reciprocal Rank Fusion: merge ranked lists by rank, not by score.

score(d) = sum over lists of weight / (k + rank_in_list(d)). Dense cosine scores and BM25 scores live on
unrelated scales, so ranks are the only fair common currency and nothing needs tuning to start.
Results are deduplicated by chunk_id and ordered deterministically.
"""
from __future__ import annotations

from copilot.retrieval.models import Candidate


def rrf_fuse(lists: dict[str, list[Candidate]], k: int = 60, weights: dict[str, float] | None = None,
             limit: int | None = None) -> list[Candidate]:
    """`lists` maps a source name ("dense", "bm25") to candidates already in rank order (rank 1 first)."""
    weights = weights or {}
    merged: dict[str, Candidate] = {}
    scores: dict[str, float] = {}
    for name, candidates in lists.items():
        weight = weights.get(name, 1.0)
        for position, cand in enumerate(candidates, start=1):
            rank = {"dense": cand.dense_rank, "bm25": cand.bm25_rank}.get(name) or position
            scores[cand.chunk_id] = scores.get(cand.chunk_id, 0.0) + weight / (k + rank)
            target = merged.get(cand.chunk_id)
            if target is None:
                merged[cand.chunk_id] = Candidate(chunk=cand.chunk)
                target = merged[cand.chunk_id]
            # keep the retrieval information from every list that found the chunk
            if cand.dense_rank is not None:
                target.dense_rank, target.dense_score = cand.dense_rank, cand.dense_score
            if cand.bm25_rank is not None:
                target.bm25_rank, target.bm25_score = cand.bm25_rank, cand.bm25_score
    ordered = sorted(
        merged.values(),
        key=lambda c: (-round(scores[c.chunk_id], 12), min(r for r in (c.dense_rank, c.bm25_rank) if r is not None),
                       c.chunk.vector_id),
    )
    for rank, cand in enumerate(ordered, start=1):
        cand.rrf_score = scores[cand.chunk_id]
        cand.rrf_rank = rank
    return ordered[:limit] if limit else ordered
