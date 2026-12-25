"""Cross-encoder reranking.

A bi-encoder (the embedding model) encodes query and chunk separately and compares vectors: fast but
approximate. A cross-encoder reads (query, chunk) together and outputs a relevance score: much more
precise but slower, so it is applied only to the ~25 fused candidates. Its score is a raw logit, not a
probability and not comparable with embedding similarity.
"""
from __future__ import annotations

import logging
from typing import Protocol, Sequence

from copilot.retrieval.models import Candidate

log = logging.getLogger(__name__)


class RerankerLike(Protocol):
    model_name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 16,
                 max_length: int = 512, device: str = "cpu") -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("loading reranker %s", self.model_name)
            self._model = CrossEncoder(self.model_name, max_length=self.max_length, device=self.device)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._load().predict([(query, t) for t in texts], batch_size=self.batch_size,
                                      show_progress_bar=False)
        return [float(s) for s in scores]


def rerank(reranker: RerankerLike, query: str, candidates: list[Candidate], top_n: int | None = None,
           decimals: int = 6) -> list[Candidate]:
    """Reorder by cross-encoder score (descending). Ties keep the fused (RRF) order, then vector_id."""
    if not candidates:
        return []
    scores = reranker.score(query, [c.chunk.text for c in candidates])
    if len(scores) != len(candidates):
        raise RuntimeError(f"reranker returned {len(scores)} scores for {len(candidates)} candidates")
    for cand, score in zip(candidates, scores):
        cand.rerank_score = round(float(score), decimals)
    ordered = sorted(
        candidates,
        key=lambda c: (-c.rerank_score, c.rrf_rank if c.rrf_rank is not None else 10**9, c.chunk.vector_id),
    )
    for rank, cand in enumerate(ordered, start=1):
        cand.rerank_rank = rank
    return ordered[:top_n] if top_n else ordered
