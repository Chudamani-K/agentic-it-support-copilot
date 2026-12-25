"""Data types passed between the retrieval stages (and shown in the decision trace)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChunkRecord:
    """A chunk and its document metadata, always read from SQLite (the source of truth)."""

    vector_id: int
    chunk_id: str
    document_id: str
    document_name: str
    document_version: int
    category: str | None
    department: str
    access_level: str
    page_number: int | None
    section_title: str
    text: str
    flagged_injection: bool = False


@dataclass
class Candidate:
    """One retrieved chunk with the evidence of how each stage ranked it."""

    chunk: ChunkRecord
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def sources(self) -> list[str]:
        return [name for name, rank in (("dense", self.dense_rank), ("bm25", self.bm25_rank)) if rank is not None]


@dataclass
class StageTrace:
    name: str
    duration_ms: float = 0.0
    detail: dict = field(default_factory=dict)
    items: list[dict] = field(default_factory=list)


@dataclass
class RetrievalResult:
    query: str
    mode: str
    scope_key: str
    final: list[Candidate]
    stages: list[StageTrace]
    total_ms: float

    def to_trace(self) -> dict:
        """JSON-serializable record of what actually happened (no fabricated events)."""
        return {
            "query": self.query,
            "mode": self.mode,
            "scope": self.scope_key,
            "total_ms": round(self.total_ms, 2),
            "stages": [
                {"name": s.name, "duration_ms": round(s.duration_ms, 2), "detail": s.detail, "items": s.items}
                for s in self.stages
            ],
            "final": [c.chunk_id for c in self.final],
        }
