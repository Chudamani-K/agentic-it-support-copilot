"""Local FAISS dense index: exact inner-product search over L2-normalized vectors.

FAISS stores only (integer vector_id -> vector). Text, metadata and access levels live in SQLite,
which is the source of truth; this file is a rebuildable cache. See docs/PHASE1_ARCHITECTURE.md §17.

Persistence: serialize_index -> temp file -> flush+fsync -> os.replace (atomic on the same volume).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

from copilot.db import utc_now

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
INDEX_FILE = "index.faiss"
META_FILE = "index.meta.json"


class IndexError_(Exception):
    """Raised for invalid FAISS store operations (duplicate ids, wrong shapes)."""


@dataclass
class LoadResult:
    status: str                  # "created" | "loaded" | "needs_rebuild"
    reason: str = ""


@dataclass
class ReconcileReport:
    expected: int = 0
    actual: int = 0
    missing: int = 0
    extra: int = 0
    added: int = 0
    removed: int = 0
    rebuilt: bool = False
    needs_reindex_all: bool = False
    notes: list[str] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.removed or self.rebuilt)


def _new_index(dim: int) -> faiss.IndexIDMap2:
    return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))


class FaissStore:
    def __init__(self, directory: Path, dim: int, embedding_model: str) -> None:
        self.directory = Path(directory)
        self.dim = dim
        self.embedding_model = embedding_model
        self.index: faiss.IndexIDMap2 = _new_index(dim)
        self.lock = threading.RLock()
        self.load_result = LoadResult("created")

    # ------------------------------------------------------------------ paths
    @property
    def index_path(self) -> Path:
        return self.directory / INDEX_FILE

    @property
    def meta_path(self) -> Path:
        return self.directory / META_FILE

    # ------------------------------------------------------------------ queries
    @property
    def ntotal(self) -> int:
        with self.lock:
            return int(self.index.ntotal)

    def ids(self) -> set[int]:
        with self.lock:
            if self.index.ntotal == 0:
                return set()
            return {int(i) for i in faiss.vector_to_array(self.index.id_map)}

    def id_checksum(self) -> str:
        with self.lock:
            arr = np.sort(faiss.vector_to_array(self.index.id_map).astype("<i8")) if self.index.ntotal else np.array([], "<i8")
        return hashlib.sha256(arr.tobytes()).hexdigest()

    def reconstruct(self, vector_id: int) -> np.ndarray:
        with self.lock:
            return self.index.reconstruct(int(vector_id))

    def search_raw(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Plain nearest-neighbour search (no ACL, no canonical tie-breaking: Phase 3 adds both)."""
        query = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        with self.lock:
            if self.index.ntotal == 0:
                return []
            scores, ids = self.index.search(query, min(k, self.index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    # ------------------------------------------------------------------ mutation
    def add(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        ids = np.asarray(ids, dtype="int64")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim or len(ids) != len(vectors):
            raise IndexError_(f"expected vectors of shape (n, {self.dim}) matching ids; got {vectors.shape}")
        if len(set(ids.tolist())) != len(ids):
            raise IndexError_("duplicate ids in add()")
        with self.lock:
            clash = self.ids() & {int(i) for i in ids}
            if clash:
                raise IndexError_(f"vector ids already present: {sorted(clash)[:5]}")
            self.index.add_with_ids(vectors, ids)

    def remove(self, ids) -> int:
        arr = np.asarray(list(ids), dtype="int64")
        if arr.size == 0:
            return 0
        with self.lock:
            return int(self.index.remove_ids(arr))

    def reset_empty(self) -> None:
        with self.lock:
            self.index = _new_index(self.dim)

    # ------------------------------------------------------------------ persistence
    def save(self, corpus_version: int | None = None) -> None:
        """Atomically write index + meta. Raises on failure; the previous files stay intact."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock:
            blob = faiss.serialize_index(self.index).tobytes()
            meta = {
                "format_version": FORMAT_VERSION,
                "faiss_version": getattr(faiss, "__version__", "unknown"),
                "embedding_model": self.embedding_model,
                "dim": self.dim,
                "metric": "inner_product_normalized",
                "ntotal": int(self.index.ntotal),
                "id_checksum": self.id_checksum(),
                "corpus_version_at_save": corpus_version,
                "saved_at": utc_now(),
            }
        self._atomic_write(self.index_path, blob)
        self._atomic_write(self.meta_path, json.dumps(meta, indent=2).encode("utf-8"))

    def _atomic_write(self, final: Path, payload: bytes) -> None:
        tmp = final.with_name(final.name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        last_exc: Exception | None = None
        for _ in range(8):  # Windows: antivirus or a lingering handle can briefly block replace
            try:
                os.replace(tmp, final)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.1)
        raise last_exc  # type: ignore[misc]

    def load_or_create(self) -> LoadResult:
        """Load the saved index. Never raises for bad files: reports `needs_rebuild` instead."""
        self.directory.mkdir(parents=True, exist_ok=True)
        for leftover in self.directory.glob("*.tmp"):  # interrupted saves
            try:
                leftover.unlink()
            except OSError:
                log.warning("could not remove leftover %s", leftover)

        with self.lock:
            if not self.index_path.exists():
                self.index = _new_index(self.dim)
                self.load_result = LoadResult("created", "no index file")
                return self.load_result
            try:
                data = np.frombuffer(self.index_path.read_bytes(), dtype="uint8")
                index = faiss.deserialize_index(data)
            except Exception as exc:
                self.index = _new_index(self.dim)
                self.load_result = LoadResult("needs_rebuild", f"index file unreadable: {type(exc).__name__}")
                return self.load_result

            problems: list[str] = []
            if index.d != self.dim:
                problems.append(f"dimension {index.d} != {self.dim}")
            if not isinstance(index, faiss.IndexIDMap2):
                try:
                    index = faiss.downcast_index(index)
                except Exception:
                    pass
            meta = self._read_meta()
            if meta is None:
                problems_soft = "meta file missing or unreadable"
            else:
                problems_soft = ""
                if meta.get("embedding_model") != self.embedding_model:
                    problems.append(
                        f"embedding model changed ({meta.get('embedding_model')} -> {self.embedding_model})"
                    )
                if meta.get("format_version") != FORMAT_VERSION:
                    problems.append("unsupported index format version")
            if problems:
                self.index = _new_index(self.dim)
                self.load_result = LoadResult("needs_rebuild", "; ".join(problems))
                return self.load_result
            if not hasattr(index, "id_map"):
                self.index = _new_index(self.dim)
                self.load_result = LoadResult("needs_rebuild", "index is not an IDMap2 index")
                return self.load_result

            self.index = index
            note = problems_soft
            if meta is not None and meta.get("id_checksum") != self.id_checksum():
                note = "index/meta checksum mismatch (reconcile will verify ids)"
            self.load_result = LoadResult("loaded", note)
            return self.load_result

    def _read_meta(self) -> dict | None:
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------------ reconcile
    def reconcile(
        self,
        expected_ids: set[int],
        fetch_vectors: Callable[[list[int]], np.ndarray],
        corpus_version: int | None = None,
    ) -> ReconcileReport:
        """Make the index contain exactly `expected_ids` (those of `indexed` documents).

        Missing ids are re-added from the vectors stored in SQLite (no embedding model call);
        extra ids (deleted/superseded/crashed ingests) are removed. Saves if anything changed.
        """
        started = time.perf_counter()
        report = ReconcileReport(expected=len(expected_ids))
        with self.lock:
            if self.load_result.status == "needs_rebuild":
                report.rebuilt = True
                report.notes.append(f"rebuilding from SQLite: {self.load_result.reason}")
                self.reset_empty()
            actual = self.ids()
            report.actual = len(actual)
            missing = sorted(expected_ids - actual)
            extra = sorted(actual - expected_ids)
            report.missing, report.extra = len(missing), len(extra)

            if extra:
                report.removed = self.remove(extra)
            for start in range(0, len(missing), 512):
                batch = missing[start:start + 512]
                vectors = fetch_vectors(batch)
                self.add(np.array(batch, dtype="int64"), vectors)
                report.added += len(batch)

            if report.changed or self.load_result.status in ("created", "needs_rebuild") and expected_ids:
                self.save(corpus_version)
            elif not self.index_path.exists():
                self.save(corpus_version)
            self.load_result = LoadResult("loaded", "")
        report.duration_ms = int((time.perf_counter() - started) * 1000)
        return report
