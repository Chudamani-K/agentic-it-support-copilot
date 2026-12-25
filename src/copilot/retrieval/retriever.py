"""The retrieval pipeline: access scope -> dense + BM25 -> RRF -> cross-encoder rerank.

`mode` selects how much of the pipeline runs (used by the evaluation to compare them):
    dense          dense only
    bm25           BM25 only
    hybrid         dense + BM25 fused with RRF
    hybrid_rerank  hybrid, then cross-encoder reranking   (the production path)
Every stage records what it actually did; `RetrievalResult.to_trace()` is the real decision trace.
"""
from __future__ import annotations

import sqlite3
import time

from copilot.auth import AuthScope
from copilot.config import Settings
from copilot.ingestion.embeddings import EmbedderLike
from copilot.ingestion.faiss_store import FaissStore
from copilot.retrieval.bm25 import Bm25Cache, Bm25Retriever
from copilot.retrieval.dense import DenseRetriever, Filters
from copilot.retrieval.fusion import rrf_fuse
from copilot.retrieval.models import Candidate, RetrievalResult, StageTrace
from copilot.retrieval.rerank import RerankerLike, rerank

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def _item(c: Candidate, *keys: str) -> dict:
    base = {
        "chunk_id": c.chunk_id, "document": c.chunk.document_name, "section": c.chunk.section_title,
        "page": c.chunk.page_number, "access_level": c.chunk.access_level,
    }
    base.update({k: getattr(c, k) for k in keys})
    if c.chunk.flagged_injection:
        base["flagged_injection"] = True
    return base


class HybridRetriever:
    def __init__(self, conn: sqlite3.Connection, embedder: EmbedderLike, store: FaissStore, settings: Settings,
                 reranker: RerankerLike | None = None, bm25_cache: Bm25Cache | None = None) -> None:
        self.conn = conn
        self.settings = settings
        self.dense = DenseRetriever(conn, embedder, store, settings.faiss_overfetch_factor, settings.faiss_score_decimals)
        self.bm25_cache = bm25_cache or Bm25Cache(conn, settings.bm25_cache_max_scopes)
        self.bm25 = Bm25Retriever(conn, self.bm25_cache)
        self.reranker = reranker

    def retrieve(self, query: str, scope: AuthScope, mode: str = "hybrid_rerank", filters: Filters | None = None,
                 dense_top_k: int | None = None, bm25_top_k: int | None = None, rrf_k: int | None = None,
                 rerank_top_n: int | None = None, rerank_max_candidates: int | None = None) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        s = self.settings
        dense_k, bm25_k = dense_top_k or s.dense_top_k, bm25_top_k or s.bm25_top_k
        rrf_k = rrf_k or s.rrf_k
        top_n = rerank_top_n or s.rerank_top_n
        max_cand = rerank_max_candidates or s.rerank_max_candidates
        started = time.perf_counter()
        stages: list[StageTrace] = []

        stages.append(StageTrace("access_scope", 0.0, {
            "scope": scope.key, "rules": [[lvl, list(deps) if deps else "any"] for lvl, deps in scope.rules],
            "filters": None if filters is None else {k: v for k, v in vars(filters).items() if v is not None},
            "note": "SQLite verifies every candidate against this scope; FAISS and BM25 never decide access",
        }))

        dense_list: list[Candidate] = []
        bm25_list: list[Candidate] = []
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            dense_list, stats = self.dense.search(query, scope, dense_k, filters)
            stages.append(StageTrace("dense", _ms(t), {
                "top_k": dense_k, "fetches": stats.fetches, "k_fetch": stats.k_fetch_final, "fetched": stats.fetched,
                "dropped_by_access_check": stats.dropped_by_acl, "widened": stats.widened, "returned": len(dense_list),
            }, [_item(c, "dense_rank", "dense_score") for c in dense_list]))
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            before = self.bm25_cache.stats.rebuilds
            bm25_list, info = self.bm25.search(query, scope, bm25_k, filters)
            info.update({"top_k": bm25_k, "returned": len(bm25_list),
                         "index_rebuilt": self.bm25_cache.stats.rebuilds > before})
            stages.append(StageTrace("bm25", _ms(t), info, [_item(c, "bm25_rank", "bm25_score") for c in bm25_list]))

        if mode == "dense":
            final = dense_list
        elif mode == "bm25":
            final = bm25_list
        else:
            t = time.perf_counter()
            fused = rrf_fuse({"dense": dense_list, "bm25": bm25_list}, k=rrf_k)
            stages.append(StageTrace("rrf_fusion", _ms(t), {
                "k": rrf_k, "dense_in": len(dense_list), "bm25_in": len(bm25_list), "unique_out": len(fused),
                "in_both_lists": sum(1 for c in fused if c.dense_rank and c.bm25_rank),
            }, [_item(c, "rrf_rank", "rrf_score", "dense_rank", "bm25_rank") for c in fused]))
            final = fused
            if mode == "hybrid_rerank":
                if self.reranker is None:
                    raise RuntimeError("mode 'hybrid_rerank' needs a reranker")
                t = time.perf_counter()
                reranked = rerank(self.reranker, query, fused[:max_cand])
                stages.append(StageTrace("rerank", _ms(t), {
                    "model": self.reranker.model_name, "candidates_in": min(len(fused), max_cand),
                    "kept_for_evidence": min(top_n, len(reranked)),
                }, [_item(c, "rerank_rank", "rerank_score", "rrf_rank") for c in reranked]))
                final = reranked
        return RetrievalResult(query, mode, scope.key, final, stages, (time.perf_counter() - started) * 1000)

    def evidence(self, result: RetrievalResult, top_n: int | None = None) -> list[Candidate]:
        """The chunks handed to the evidence grader: the best `top_n` of the final ranking."""
        return result.final[: (top_n or self.settings.rerank_top_n)]


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
