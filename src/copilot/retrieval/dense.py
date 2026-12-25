"""Dense retrieval: exact FAISS search, then SQLite decides what the caller may see.

FAISS returns only (vector_id, score). Every candidate is verified against SQLite (document status
`indexed`, access level, department, optional metadata filters) BEFORE it can leave this module.
If too few candidates survive, the search is widened until enough are found or the index is exhausted,
so the result equals a brute-force search over only the authorized vectors (docs §17.5).

Ordering is deterministic (docs §17.5.1): scores are quantized, then sorted by score descending and
`vector_id` ascending. `brute_force_search` applies the same rule and is the test oracle.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np

from copilot.auth import AuthScope
from copilot.ingestion.embeddings import EmbedderLike
from copilot.ingestion.faiss_store import FaissStore
from copilot.retrieval.models import Candidate, ChunkRecord


@dataclass(frozen=True)
class Filters:
    """Optional narrowing on top of the access scope. They can only remove results, never add."""

    categories: tuple[str, ...] | None = None
    departments: tuple[str, ...] | None = None
    document_ids: tuple[str, ...] | None = None

    def sql(self, alias: str = "d") -> tuple[str, list]:
        parts, params = [], []
        for column, values in (("category", self.categories), ("department", self.departments),
                               ("document_id", self.document_ids)):
            if values is not None:
                if not values:
                    return "0", []
                parts.append(f"{alias}.{column} IN ({','.join('?' * len(values))})")
                params.extend(values)
        return (" AND ".join(parts) or "1"), params


_SELECT = (
    "SELECT v.vector_id, c.chunk_id, c.document_id, d.document_name, d.version AS document_version, d.category, "
    "d.department, d.access_level, c.page_number, c.section_title, c.text, c.flagged_injection "
    "FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id "
    "JOIN documents d ON d.document_id = c.document_id AND d.version = c.version "
)


def row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    return ChunkRecord(
        vector_id=row["vector_id"], chunk_id=row["chunk_id"], document_id=row["document_id"],
        document_name=row["document_name"], document_version=row["document_version"], category=row["category"],
        department=row["department"], access_level=row["access_level"], page_number=row["page_number"],
        section_title=row["section_title"] or "", text=row["text"], flagged_injection=bool(row["flagged_injection"]),
    )


def allowed_chunks(conn: sqlite3.Connection, vector_ids: list[int], scope: AuthScope,
                   filters: Filters | None = None) -> dict[int, ChunkRecord]:
    """Of the given vector ids, those the scope (and filters) may see, with their SQLite metadata."""
    scope_sql, scope_params = scope.sql("d")
    filter_sql, filter_params = (filters or Filters()).sql("d")
    out: dict[int, ChunkRecord] = {}
    for start in range(0, len(vector_ids), 500):
        batch = vector_ids[start:start + 500]
        marks = ",".join("?" * len(batch))
        sql = f"{_SELECT} WHERE v.vector_id IN ({marks}) AND {scope_sql} AND {filter_sql}"
        for row in conn.execute(sql, [*batch, *scope_params, *filter_params]):
            out[row["vector_id"]] = row_to_chunk(row)
    return out


def quantize(score: float, decimals: int) -> float:
    return round(float(score), decimals)


@dataclass
class DenseStats:
    fetches: int = 0
    k_fetch_final: int = 0
    fetched: int = 0
    allowed: int = 0
    dropped_by_acl: int = 0
    widened: bool = False
    notes: list[str] = field(default_factory=list)


class DenseRetriever:
    def __init__(self, conn: sqlite3.Connection, embedder: EmbedderLike, store: FaissStore,
                 overfetch_factor: int = 4, score_decimals: int = 6) -> None:
        self.conn = conn
        self.embedder = embedder
        self.store = store
        self.overfetch_factor = max(1, overfetch_factor)
        self.decimals = score_decimals

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.encode([query])[0]

    def search(self, query: str, scope: AuthScope, top_k: int, filters: Filters | None = None,
               query_vector: np.ndarray | None = None) -> tuple[list[Candidate], DenseStats]:
        vector = self.embed_query(query) if query_vector is None else query_vector
        return self.search_vector(vector, scope, top_k, filters)

    def search_vector(self, vector: np.ndarray, scope: AuthScope, top_k: int,
                      filters: Filters | None = None) -> tuple[list[Candidate], DenseStats]:
        stats = DenseStats()
        ntotal = self.store.ntotal
        if ntotal == 0 or top_k <= 0:
            return [], stats
        k_fetch = min(max(top_k * self.overfetch_factor, top_k), ntotal)
        while True:
            hits = self.store.search_raw(vector, k_fetch)
            stats.fetches += 1
            stats.fetched = len(hits)
            quantized = {vid: quantize(score, self.decimals) for vid, score in hits}
            allowed = allowed_chunks(self.conn, [vid for vid, _ in hits], scope, filters)
            ordered = sorted(allowed, key=lambda vid: (-quantized[vid], vid))
            exhausted = k_fetch >= ntotal
            if len(ordered) >= top_k:
                s_star = quantized[ordered[top_k - 1]]
                weakest = min(quantized.values())
                # a tie with the top_k-th score could continue beyond the fetched window: widen until it cannot
                done = exhausted or weakest < s_star
            else:
                done = exhausted
            if done:
                break
            k_fetch = min(k_fetch * 2, ntotal)
            stats.widened = True
        stats.k_fetch_final = k_fetch
        stats.allowed = len(ordered)
        stats.dropped_by_acl = len(hits) - len(ordered)
        candidates = [
            Candidate(chunk=allowed[vid], dense_rank=rank, dense_score=quantized[vid])
            for rank, vid in enumerate(ordered[:top_k], start=1)
        ]
        return candidates, stats


def brute_force_search(conn: sqlite3.Connection, vector: np.ndarray, scope: AuthScope, top_k: int,
                       filters: Filters | None = None, decimals: int = 6) -> list[tuple[int, float]]:
    """Reference implementation: exact search over only the authorized vectors using the embeddings
    stored in SQLite (independent of FAISS). Same quantization and tie-breaking as the retriever."""
    scope_sql, scope_params = scope.sql("d")
    filter_sql, filter_params = (filters or Filters()).sql("d")
    rows = conn.execute(
        "SELECT v.vector_id, v.embedding FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id "
        "JOIN documents d ON d.document_id = c.document_id AND d.version = c.version "
        f"WHERE {scope_sql} AND {filter_sql} ORDER BY v.vector_id", [*scope_params, *filter_params]).fetchall()
    if not rows:
        return []
    ids = np.array([r["vector_id"] for r in rows], dtype="int64")
    matrix = np.stack([np.frombuffer(r["embedding"], dtype="<f4") for r in rows]).astype(np.float32)
    scores = matrix @ np.asarray(vector, dtype=np.float32)
    quantized = np.round(scores.astype(np.float64), decimals)
    order = np.lexsort((ids, -quantized))
    return [(int(ids[i]), float(quantized[i])) for i in order[:top_k]]
