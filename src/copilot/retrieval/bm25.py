"""BM25 keyword retrieval (rank_bm25.BM25Okapi) with a per-authorization-scope cache.

Dense embeddings blur exact tokens such as error codes (`GC-5003`, `0x80070643`), product names and
acronyms; BM25 captures them. The index for one scope is built only from chunks that scope may see,
so a BM25 result can never contain an unauthorized chunk. Indexes are cached per scope and rebuilt
lazily when `corpus_state.version` changes (any add / update / delete / reindex bumps it); a chat
request never rebuilds an index that is still current. See docs/PHASE1_ARCHITECTURE.md §5.3.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from copilot.auth import AuthScope
from copilot.db import get_corpus_version
from copilot.retrieval.dense import Filters, allowed_chunks
from copilot.retrieval.models import Candidate

# alphanumeric runs, optionally joined by - _ . so "gc-5003", "0x80070643", "v2.1", "wi-fi" stay whole
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or that the this to was what when where "
    "which who will with you your do does my our we can should".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; a compound like "gc-5003" also emits its parts ("gc", "5003") so both forms match."""
    tokens: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        parts = re.split(r"[-_.]", raw)
        if len(parts) > 1:
            tokens.append(raw)
            tokens.extend(parts)
        else:
            tokens.append(raw)
    return [t for t in tokens if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


@dataclass
class Bm25Index:
    scope_key: str
    corpus_version: int
    vector_ids: list[int]
    bm25: BM25Okapi | None
    built_at: float = field(default_factory=time.time)
    build_ms: float = 0.0

    @property
    def size(self) -> int:
        return len(self.vector_ids)

    def scores(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        if self.bm25 is None or not tokens:
            return np.zeros(self.size)
        return np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)


@dataclass
class CacheStats:
    hits: int = 0
    rebuilds: int = 0
    evictions: int = 0


class Bm25Cache:
    """scope key -> Bm25Index, LRU-bounded, invalidated by `corpus_state.version`."""

    def __init__(self, conn: sqlite3.Connection, max_scopes: int = 16) -> None:
        self.conn = conn
        self.max_scopes = max(1, max_scopes)
        self.stats = CacheStats()
        self._entries: OrderedDict[str, Bm25Index] = OrderedDict()
        self._lock = threading.RLock()
        self._build_locks: dict[str, threading.Lock] = {}

    def get(self, scope: AuthScope) -> Bm25Index:
        version = get_corpus_version(self.conn)          # one cheap SELECT per request
        key = scope.key
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.corpus_version == version:
                self._entries.move_to_end(key)
                self.stats.hits += 1
                return entry
            build_lock = self._build_locks.setdefault(key, threading.Lock())
        with build_lock:                                 # one rebuild per scope; other scopes are not blocked
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and entry.corpus_version == version:
                    self.stats.hits += 1
                    return entry
            entry = self._build(scope, version)
            with self._lock:
                self._entries[key] = entry
                self._entries.move_to_end(key)
                self.stats.rebuilds += 1
                while len(self._entries) > self.max_scopes:
                    self._entries.popitem(last=False)
                    self.stats.evictions += 1
            return entry

    def invalidate_all(self) -> None:
        with self._lock:
            self._entries.clear()

    def info(self) -> dict:
        with self._lock:
            return {"scopes_cached": len(self._entries), "hits": self.stats.hits, "rebuilds": self.stats.rebuilds,
                    "evictions": self.stats.evictions, "corpus_version": get_corpus_version(self.conn)}

    def _build(self, scope: AuthScope, version: int) -> Bm25Index:
        started = time.perf_counter()
        scope_sql, params = scope.sql("d")
        rows = self.conn.execute(
            "SELECT v.vector_id, c.text FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id "
            "JOIN documents d ON d.document_id = c.document_id AND d.version = c.version "
            f"WHERE {scope_sql} ORDER BY v.vector_id", params).fetchall()
        ids = [r["vector_id"] for r in rows]
        corpus = [tokenize(r["text"]) for r in rows]
        bm25 = BM25Okapi(corpus) if corpus and any(corpus) else None
        return Bm25Index(scope.key, version, ids, bm25, build_ms=(time.perf_counter() - started) * 1000)


class Bm25Retriever:
    def __init__(self, conn: sqlite3.Connection, cache: Bm25Cache) -> None:
        self.conn = conn
        self.cache = cache

    def search(self, query: str, scope: AuthScope, top_k: int,
               filters: Filters | None = None) -> tuple[list[Candidate], dict]:
        index = self.cache.get(scope)
        info = {"index_size": index.size, "query_tokens": tokenize(query), "corpus_version": index.corpus_version}
        if index.size == 0 or top_k <= 0:
            return [], info
        scores = index.scores(query)
        ids = np.asarray(index.vector_ids, dtype="int64")
        order = np.lexsort((ids, -scores))                 # score descending, vector_id ascending
        order = [i for i in order if scores[i] > 0]
        if filters is not None:                            # narrowing filters apply before the top-k cut
            keep = set(allowed_chunks(self.conn, [int(ids[i]) for i in order], scope, filters))
            order = [i for i in order if int(ids[i]) in keep]
        chosen = order[:top_k]
        records = allowed_chunks(self.conn, [int(ids[i]) for i in chosen], scope)   # re-verify against SQLite
        out: list[Candidate] = []
        for i in chosen:
            record = records.get(int(ids[i]))
            if record is not None:
                out.append(Candidate(chunk=record, bm25_rank=len(out) + 1, bm25_score=float(scores[i])))
        info["matched"] = len(order)
        return out, info
