"""Ingestion service: validate -> extract -> clean/redact -> chunk -> embed -> SQLite + FAISS.

Write order (docs/PHASE1_ARCHITECTURE.md §17.4): SQLite rows first, FAISS saved second, and the
document becomes searchable (`indexed`) only in the last SQLite transaction. A crash at any point
leaves a state that `startup_recovery()` repairs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from copilot.config import Settings
from copilot.db import bump_corpus_version, get_corpus_version, transaction, utc_now
from copilot.ingestion.chunking import chunk_blocks
from copilot.ingestion.embeddings import EmbedderLike
from copilot.ingestion.extract import ExtractionError, extract
from copilot.ingestion.faiss_store import FaissStore, ReconcileReport
from copilot.schemas import ACCESS_LEVELS, FILE_TYPES, Block, Chunk
from copilot.secrets import looks_like_injection, redact_secrets, redact_table

log = logging.getLogger(__name__)

_DOC_ID = re.compile(r"^doc_[0-9a-f]{16}$")
_MAGIC = {"pdf": (b"%PDF-",), "docx": (b"PK\x03\x04",)}


class IngestionError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class IngestResult:
    status: str                         # indexed | duplicate | possible_new_version | failed
    document_id: str | None = None
    version: int | None = None
    message: str = ""
    error_code: str | None = None
    chunk_count: int = 0
    secrets_redacted: int = 0
    flagged_chunks: int = 0
    candidate_document_id: str | None = None   # possible_new_version: the document it may replace


SNAPSHOT_FORMAT = "sanitized-blocks-v1"
SNAPSHOT_NAME = "source.json"
_MARK = "[REDACTED_SECRET]"


def blocks_to_snapshot(blocks: list[Block], page_count: int | None, redacted: int) -> bytes:
    """The only persistent copy of an uploaded document: already-redacted structured blocks as JSON.

    The original upload is never written to disk."""
    payload = {
        "format": SNAPSHOT_FORMAT, "page_count": page_count, "secrets_redacted": redacted,
        "blocks": [{"kind": b.kind, "text": b.text, "page": b.page, "level": b.level, "ordered": b.ordered,
                    "rows": b.rows} for b in blocks],
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def snapshot_to_blocks(raw: bytes) -> tuple[list[Block], int | None, int]:
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("format") != SNAPSHOT_FORMAT:
        raise ExtractionError("stored source has an unknown format")
    blocks = [Block(b["kind"], b.get("text", ""), b.get("page"), b.get("level", 0), b.get("ordered", False),
                    [list(r) for r in b.get("rows", [])]) for b in payload["blocks"]]
    return blocks, payload.get("page_count"), int(payload.get("secrets_redacted", 0))


def _write_atomic(path: Path, data: bytes) -> None:
    """tmp file in the same folder -> fsync -> rename. Only sanitized bytes ever reach the disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _shred(path: Path) -> None:
    """Best-effort removal of a legacy unredacted original: overwrite with zeros, then unlink.
    (On SSDs and journaling filesystems an overwrite cannot be guaranteed; treat the data folder as sensitive.)"""
    try:
        size = path.stat().st_size
        with open(path, "r+b") as f:
            f.write(b"\0" * size)
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        pass
    path.unlink(missing_ok=True)


def sanitize_filename(name: str) -> str:
    """Display name only: never used as a filesystem path."""
    base = PureWindowsPath(PurePosixPath(name).name).name
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip().strip(".")
    return base[:200] or "unnamed"


def _file_type(filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in FILE_TYPES:
        raise IngestionError("unsupported_type", f"unsupported file type '.{ext}'. Allowed: PDF, DOCX, TXT")
    return ext


def validate_upload(data: bytes, filename: str, max_bytes: int) -> str:
    """Return the file type, or raise IngestionError. Checks extension, size, emptiness, magic bytes."""
    file_type = _file_type(filename)
    if len(data) == 0:
        raise IngestionError("empty_file", "the uploaded file is empty")
    if len(data) > max_bytes:
        raise IngestionError("too_large", f"file exceeds the {max_bytes // (1024 * 1024)} MB limit")
    magic = _MAGIC.get(file_type)
    if magic and not data.lstrip()[:8].startswith(magic):
        raise IngestionError("bad_content", f"content does not look like a {file_type.upper()} file")
    return file_type


class IngestionService:
    def __init__(self, conn: sqlite3.Connection, embedder: EmbedderLike, store: FaissStore, settings: Settings) -> None:
        self.conn = conn
        self.embedder = embedder
        self.store = store
        self.settings = settings
        self._lock = threading.RLock()  # one ingest/delete at a time (single-process design)

    # ------------------------------------------------------------------ public API
    def ingest(
        self,
        data: bytes,
        filename: str,
        *,
        category: str | None = None,
        department: str = "all",
        access_level: str = "internal",
        uploaded_by: str = "admin",
        replaces_document_id: str | None = None,
    ) -> IngestResult:
        with self._lock:
            name = sanitize_filename(filename)
            department = (department or "all").strip() or "all"
            if access_level not in ACCESS_LEVELS:
                return IngestResult("failed", message=f"access_level must be one of {ACCESS_LEVELS}",
                                    error_code="invalid_metadata")
            if replaces_document_id is not None and not _DOC_ID.match(replaces_document_id):
                return IngestResult("failed", message="invalid document id", error_code="invalid_metadata")

            sha = hashlib.sha256(data).hexdigest()
            file_type_or_unknown = Path(name).suffix.lower().lstrip(".") or "unknown"

            try:
                file_type = validate_upload(data, name, self.settings.max_upload_bytes)
            except IngestionError as exc:
                return self._record_rejected(name, sha, file_type_or_unknown, category, department,
                                             access_level, uploaded_by, exc)

            dup = self.conn.execute(
                "SELECT document_id, version FROM documents WHERE content_sha256 = ? AND status = 'indexed'", (sha,)
            ).fetchone()
            if dup:
                return IngestResult("duplicate", dup["document_id"], dup["version"],
                                    "identical content is already indexed", chunk_count=0)

            if replaces_document_id is None:
                same_name = self.conn.execute(
                    "SELECT document_id FROM documents WHERE lower(document_name) = lower(?) "
                    "AND department = ? AND status = 'indexed'", (name, department)
                ).fetchone()
                if same_name:
                    return IngestResult(
                        "possible_new_version", candidate_document_id=same_name["document_id"],
                        message=("a document with this name already exists; re-submit with "
                                 "replaces_document_id to create a new version"),
                    )
                document_id, version = "doc_" + uuid.uuid4().hex[:16], 1
            else:
                row = self.conn.execute(
                    "SELECT MAX(version) AS v FROM documents WHERE document_id = ? AND status != 'deleted'",
                    (replaces_document_id,),
                ).fetchone()
                if row["v"] is None:
                    return IngestResult("failed", message="document to replace was not found",
                                        error_code="not_found")
                document_id, version = replaces_document_id, row["v"] + 1

            def load():
                ex = extract(data, file_type)
                return ex.blocks, ex.page_count, 0

            return self._process(
                document_id, version, name, sha, file_type, load, category, department,
                access_level, uploaded_by, reindex_of=None,
            )

    def reindex_document(self, document_id: str) -> IngestResult:
        """Rebuild chunks and vectors from the stored source file as a new version (reindex_of = old)."""
        with self._lock:
            if not _DOC_ID.match(document_id or ""):
                return IngestResult("failed", message="invalid document id", error_code="invalid_metadata")
            row = self.conn.execute(
                "SELECT * FROM documents WHERE document_id = ? AND status = 'indexed'", (document_id,)
            ).fetchone()
            if row is None:
                return IngestResult("failed", message="no indexed version of this document", error_code="not_found")
            source = self._source_file(row["source_path"])
            if source is None or not source.exists():
                return IngestResult("failed", document_id, row["version"],
                                    "stored source file is missing; re-upload the document",
                                    error_code="source_missing")
            raw = source.read_bytes()
            legacy = source.suffix != ".json"                 # an old unredacted original (pre-sanitized storage)
            file_type = row["file_type"]

            def load():
                if legacy:
                    ex = extract(raw, file_type)
                    return ex.blocks, ex.page_count, 0
                return snapshot_to_blocks(raw)

            new_version = self.conn.execute(
                "SELECT MAX(version) AS v FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()["v"] + 1
            return self._process(
                document_id, new_version, row["document_name"], row["content_sha256"], file_type, load,
                row["category"], row["department"], row["access_level"], row["uploaded_by"] or "admin",
                reindex_of=row["version"],
            )

    def delete_document(self, document_id: str) -> bool:
        """Delete all versions: unsearchable immediately, then vectors/chunks/source files are removed."""
        with self._lock:
            if not _DOC_ID.match(document_id or ""):
                return False
            rows = self.conn.execute(
                "SELECT version, status FROM documents WHERE document_id = ? AND status != 'deleted'", (document_id,)
            ).fetchall()
            if not rows:
                return False
            was_indexed = any(r["status"] == "indexed" for r in rows)
            with transaction(self.conn):
                self.conn.execute(
                    "UPDATE documents SET status = 'deleted' WHERE document_id = ? AND status != 'deleted'",
                    (document_id,),
                )
                if was_indexed:
                    bump_corpus_version(self.conn)
            vector_ids = self._vector_ids_for(document_id)
            self._remove_vectors(vector_ids)
            with transaction(self.conn):
                self._purge_rows(document_id)
            shutil.rmtree(self.settings.uploads / document_id, ignore_errors=True)
            return True

    def list_documents(self, include_deleted: bool = False) -> list[dict]:
        sql = ("SELECT document_id, version, document_name, file_type, category, department, access_level, status, "
               "error_message, page_count, chunk_count, secrets_redacted, flagged_chunks, chunk_size, chunk_overlap, "
               "embedding_model, reindex_of, uploaded_by, uploaded_at, indexed_at FROM documents")
        if not include_deleted:
            sql += " WHERE status != 'deleted'"
        sql += " ORDER BY uploaded_at DESC, document_id, version DESC"
        return [dict(r) for r in self.conn.execute(sql)]

    # ------------------------------------------------------------------ startup recovery
    def startup_recovery(self) -> ReconcileReport:
        """Repair state after a crash or a missing/corrupt FAISS file. Call once at application start."""
        with self._lock:
            changed = False
            stuck = self.conn.execute(
                "SELECT document_id, version FROM documents WHERE status IN ('pending','processing')"
            ).fetchall()
            if stuck:
                with transaction(self.conn):
                    for r in stuck:
                        self.conn.execute(
                            "UPDATE documents SET status = 'failed', error_message = ? "
                            "WHERE document_id = ? AND version = ?",
                            ("interrupted during ingestion (recovered at startup)", r["document_id"], r["version"]),
                        )
                        self._purge_version_rows(r["document_id"], r["version"])
                changed = True

            # indexed documents whose chunks lack a stored embedding cannot be searched or rebuilt
            broken = self.conn.execute(
                "SELECT DISTINCT d.document_id, d.version FROM documents d "
                "JOIN chunks c ON c.document_id = d.document_id AND c.version = d.version "
                "LEFT JOIN chunk_vectors v ON v.chunk_id = c.chunk_id "
                "WHERE d.status = 'indexed' AND v.vector_id IS NULL"
            ).fetchall()
            if broken:
                with transaction(self.conn):
                    for r in broken:
                        self.conn.execute(
                            "UPDATE documents SET status = 'failed', error_message = ? "
                            "WHERE document_id = ? AND version = ?",
                            ("chunks without stored embeddings; reindex required", r["document_id"], r["version"]),
                        )
                changed = True
            if changed:
                with transaction(self.conn):
                    bump_corpus_version(self.conn)

            sanitized, unsanitized = self._sanitize_legacy_sources()
            swept = self._sweep_uploads()

            self.store.load_or_create()
            report = self._reconcile()
            if sanitized:
                report.notes.append(f"{sanitized} stored original file(s) replaced by sanitized snapshots")
            if unsanitized:
                report.notes.append(f"WARNING: {unsanitized} stored original file(s) could not be sanitized and were "
                                    "left in place; re-upload those documents")
            if swept:
                report.notes.append(f"{swept} orphaned or stale file(s) removed from the uploads folder")
            if stuck:
                report.notes.append(f"{len(stuck)} interrupted ingest(s) marked failed")
            if broken:
                report.notes.append(f"{len(broken)} indexed document(s) had no stored embeddings and were marked failed")
            return report

    def reconcile(self) -> ReconcileReport:
        with self._lock:
            return self._reconcile()

    # ------------------------------------------------------------------ internals
    def _reconcile(self) -> ReconcileReport:
        model = self.embedder.model_name
        base = ("FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id "
                "JOIN documents d ON d.document_id = c.document_id AND d.version = c.version "
                "WHERE d.status = 'indexed'")
        expected = {r["vector_id"] for r in self.conn.execute(
            f"SELECT v.vector_id {base} AND v.embedding_model = ?", (model,))}
        stale = self.conn.execute(
            f"SELECT COUNT(*) AS n {base} AND v.embedding_model != ?", (model,)).fetchone()["n"]
        report = self.store.reconcile(expected, self._fetch_vectors, get_corpus_version(self.conn))
        if stale:
            # vectors made by a different embedding model must not be mixed in: they need re-embedding
            report.needs_reindex_all = True
            report.notes.append(f"{stale} stored vector(s) were made by a different embedding model; "
                                "reindex all documents")
        return report

    def _fetch_vectors(self, ids: list[int]) -> np.ndarray:
        out: dict[int, np.ndarray] = {}
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            marks = ",".join("?" * len(batch))
            for r in self.conn.execute(
                f"SELECT vector_id, embedding FROM chunk_vectors WHERE vector_id IN ({marks})", batch
            ):
                out[r["vector_id"]] = np.frombuffer(r["embedding"], dtype="<f4")
        return np.stack([out[i] for i in ids]).astype(np.float32)

    def _source_file(self, source_path: str | None) -> Path | None:
        if not source_path:
            return None
        path = (self.settings.uploads / source_path).resolve()
        try:
            path.relative_to(self.settings.uploads.resolve())
        except ValueError:
            return None
        return path

    def _record_rejected(self, name, sha, file_type, category, department, access_level, uploaded_by,
                         exc: IngestionError) -> IngestResult:
        document_id, version = "doc_" + uuid.uuid4().hex[:16], 1
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO documents (document_id, version, document_name, content_sha256, file_type, category, "
                "department, access_level, status, error_message, uploaded_by, uploaded_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (document_id, version, name, sha, file_type, category, department, access_level, "failed",
                 f"{exc.code}: {exc.message}"[:500], uploaded_by, utc_now()),
            )
        return IngestResult("failed", document_id, version, exc.message, error_code=exc.code)

    def _process(self, document_id, version, name, sha, file_type, load, category, department, access_level,
                 uploaded_by, reindex_of) -> IngestResult:
        s = self.settings
        source_rel = f"{document_id}/v{version}/{SNAPSHOT_NAME}"
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO documents (document_id, version, document_name, content_sha256, file_type, category, "
                "department, access_level, status, chunk_size, chunk_overlap, embedding_model, source_path, "
                "reindex_of, uploaded_by, uploaded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (document_id, version, name, sha, file_type, category, department, access_level, "processing",
                 s.chunk_size_tokens, s.chunk_overlap_tokens, self.embedder.model_name, source_rel, reindex_of,
                 uploaded_by, utc_now()),
            )
        vector_ids: list[int] = []
        in_faiss = False
        try:
            raw_blocks, page_count, redacted_before = load()
            blocks, redacted_now = self._redact_blocks(raw_blocks)       # idempotent on already-sanitized input
            redacted = redacted_before + redacted_now
            # the sanitized snapshot is the only thing written to disk; the original upload never is
            _write_atomic(s.uploads / source_rel, blocks_to_snapshot(blocks, page_count, redacted))
            chunks = chunk_blocks(blocks, name, self.embedder.count_tokens, s.chunk_size_tokens,
                                  s.chunk_overlap_tokens, s.min_chunk_tokens)
            if not chunks:
                raise ExtractionError("the document produced no text chunks")
            for chunk in chunks:
                chunk.flagged_injection = looks_like_injection(chunk.text)
                chunk.secrets_redacted = chunk.text.count("[REDACTED_SECRET]")
            vectors = self.embedder.encode([c.text for c in chunks])
            if vectors.shape != (len(chunks), self.embedder.dim):
                raise RuntimeError(f"embedder returned shape {vectors.shape}")
            flagged = sum(1 for c in chunks if c.flagged_injection)

            # Step 1 (SQLite): chunks + embeddings, document stays 'processing'
            with transaction(self.conn):
                vector_ids = self._insert_chunks(document_id, version, chunks, vectors)
                self.conn.execute(
                    "UPDATE documents SET page_count = ?, chunk_count = ?, secrets_redacted = ?, flagged_chunks = ? "
                    "WHERE document_id = ? AND version = ?",
                    (page_count, len(chunks), redacted, flagged, document_id, version),
                )
            # Step 2 (FAISS): add and save atomically
            self.store.add(np.array(vector_ids, dtype="int64"), vectors)
            in_faiss = True
            self.store.save(get_corpus_version(self.conn))
            # Step 3 (SQLite): this transaction is what makes the document searchable
            with transaction(self.conn):
                old = self.conn.execute(
                    "SELECT version FROM documents WHERE document_id = ? AND status = 'indexed'", (document_id,)
                ).fetchall()
                self.conn.execute(
                    "UPDATE documents SET status = 'superseded' WHERE document_id = ? AND status = 'indexed'",
                    (document_id,),
                )
                self.conn.execute(
                    "UPDATE documents SET status = 'indexed', indexed_at = ?, error_message = NULL "
                    "WHERE document_id = ? AND version = ?", (utc_now(), document_id, version),
                )
                bump_corpus_version(self.conn)
        except Exception as exc:  # any failure: clean up and record it, never leave a half-indexed document
            self._cleanup_failed(document_id, version, vector_ids, in_faiss, exc)
            code = "extraction_failed" if isinstance(exc, ExtractionError) else "ingestion_failed"
            message = str(exc) if isinstance(exc, ExtractionError) else f"{type(exc).__name__}: {str(exc)[:200]}"
            return IngestResult("failed", document_id, version, message, error_code=code)

        # Step 4: remove vectors of superseded versions (failure is repaired by reconcile)
        try:
            for r in old:
                self._retire_version(document_id, r["version"])
                self._drop_source(document_id, r["version"])
        except Exception:
            log.exception("cleanup of superseded version failed; reconcile will repair it")

        return IngestResult("indexed", document_id, version, "indexed", chunk_count=len(chunks),
                            secrets_redacted=redacted, flagged_chunks=flagged)

    def _redact_blocks(self, blocks: list[Block]) -> tuple[list[Block], int]:
        total = 0
        out: list[Block] = []
        for b in blocks:
            if b.kind == "table":
                rows, n = redact_table(b.rows)
                total += n
                out.append(Block("table", page=b.page, rows=rows))
            else:
                text, n = redact_secrets(b.text)
                total += n
                out.append(Block(b.kind, text, b.page, b.level, b.ordered))
        return out, total

    def _insert_chunks(self, document_id: str, version: int, chunks: list[Chunk], vectors: np.ndarray) -> list[int]:
        ids: list[int] = []
        for chunk, vec in zip(chunks, vectors):
            chunk_id = f"{document_id}:v{version}:{chunk.chunk_index:04d}"
            self.conn.execute(
                "INSERT INTO chunks (chunk_id, document_id, version, chunk_index, page_number, section_title, text, "
                "token_count, flagged_injection, secrets_redacted) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (chunk_id, document_id, version, chunk.chunk_index, chunk.page_number, chunk.section_title,
                 chunk.text, chunk.token_count, int(chunk.flagged_injection), chunk.secrets_redacted),
            )
            cur = self.conn.execute(
                "INSERT INTO chunk_vectors (chunk_id, embedding, embedding_model) VALUES (?,?,?)",
                (chunk_id, np.asarray(vec, dtype="<f4").tobytes(), self.embedder.model_name),
            )
            ids.append(int(cur.lastrowid))
        return ids

    def _cleanup_failed(self, document_id: str, version: int, vector_ids: list[int], in_faiss: bool,
                        exc: Exception) -> None:
        log.warning("ingestion of %s v%s failed: %s", document_id, version, type(exc).__name__)
        try:
            if in_faiss and vector_ids:
                self.store.remove(vector_ids)
                try:
                    self.store.save(get_corpus_version(self.conn))
                except Exception:
                    log.exception("could not save index after rollback; reconcile will repair it")
            with transaction(self.conn):
                self._purge_version_rows(document_id, version)
                msg = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ExtractionError) else str(exc)
                self.conn.execute(
                    "UPDATE documents SET status = 'failed', error_message = ?, chunk_count = NULL "
                    "WHERE document_id = ? AND version = ?", (msg[:500], document_id, version),
                )
            shutil.rmtree(self.settings.uploads / document_id / f"v{version}", ignore_errors=True)
        except Exception:
            log.exception("cleanup after failed ingestion also failed; startup recovery will repair it")

    def _drop_source(self, document_id: str, version: int) -> None:
        """Remove the stored (sanitized) source of a version that is no longer current."""
        shutil.rmtree(self.settings.uploads / document_id / f"v{version}", ignore_errors=True)
        with transaction(self.conn):
            self.conn.execute("UPDATE documents SET source_path = NULL WHERE document_id = ? AND version = ?",
                              (document_id, version))

    def _sanitize_legacy_sources(self) -> tuple[int, int]:
        """Replace stored unredacted originals (written by earlier versions) with sanitized snapshots.

        Chunks and vectors are unchanged (they were redacted before indexing); only the stored source changes.
        An original that cannot be converted is left in place and reported, never silently destroyed."""
        done = failed = 0
        rows = self.conn.execute(
            "SELECT document_id, version, file_type, source_path FROM documents "
            "WHERE status = 'indexed' AND source_path IS NOT NULL AND source_path NOT LIKE '%.json'").fetchall()
        for r in rows:
            path = self._source_file(r["source_path"])
            if path is None or not path.exists():
                continue
            try:
                ex = extract(path.read_bytes(), r["file_type"])
                blocks, redacted = self._redact_blocks(ex.blocks)
                rel = f"{r['document_id']}/v{r['version']}/{SNAPSHOT_NAME}"
                _write_atomic(self.settings.uploads / rel, blocks_to_snapshot(blocks, ex.page_count, redacted))
                with transaction(self.conn):
                    self.conn.execute("UPDATE documents SET source_path = ? WHERE document_id = ? AND version = ?",
                                      (rel, r["document_id"], r["version"]))
                _shred(path)
                done += 1
            except Exception as exc:
                log.warning("could not sanitize stored source of %s v%s: %s", r["document_id"], r["version"],
                            type(exc).__name__)
                failed += 1
        return done, failed

    _UPLOAD_PATH = re.compile(r"^doc_[0-9a-f]{16}/v\d+/")

    def _sweep_uploads(self) -> int:
        """Delete everything under uploads/ that is not the stored source of a currently indexed document:
        temp files and half-written snapshots from a crash, sources of failed/superseded/deleted versions,
        and orphans. Files outside the doc_*/v*/ layout are left alone."""
        root = self.settings.uploads
        if not root.exists():
            return 0
        keep = set()
        for r in self.conn.execute(
                "SELECT source_path FROM documents WHERE status = 'indexed' AND source_path IS NOT NULL"):
            keep.add(r["source_path"].replace("\\", "/"))
        removed = 0
        for path in sorted(root.rglob("*"), reverse=True):           # children before their folders
            rel = path.relative_to(root).as_posix()
            if path.is_file() and self._UPLOAD_PATH.match(rel) and rel not in keep:
                _shred(path)
                removed += 1
            elif path.is_dir() and (self._UPLOAD_PATH.match(rel + "/") or re.fullmatch(r"doc_[0-9a-f]{16}", rel)):
                try:
                    path.rmdir()                                       # only succeeds when empty
                except OSError:
                    pass
        return removed

    def _retire_version(self, document_id: str, version: int) -> None:
        ids = [r["vector_id"] for r in self.conn.execute(
            "SELECT v.vector_id FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id "
            "WHERE c.document_id = ? AND c.version = ?", (document_id, version))]
        self._remove_vectors(ids)
        with transaction(self.conn):
            self.conn.execute(
                "DELETE FROM chunk_vectors WHERE chunk_id IN "
                "(SELECT chunk_id FROM chunks WHERE document_id = ? AND version = ?)", (document_id, version))

    def _remove_vectors(self, ids: list[int]) -> None:
        if ids:
            self.store.remove(ids)
            self.store.save(get_corpus_version(self.conn))

    def _vector_ids_for(self, document_id: str) -> list[int]:
        return [r["vector_id"] for r in self.conn.execute(
            "SELECT v.vector_id FROM chunk_vectors v JOIN chunks c ON c.chunk_id = v.chunk_id "
            "WHERE c.document_id = ?", (document_id,))]

    def _purge_version_rows(self, document_id: str, version: int) -> None:
        self.conn.execute(
            "DELETE FROM chunk_vectors WHERE chunk_id IN "
            "(SELECT chunk_id FROM chunks WHERE document_id = ? AND version = ?)", (document_id, version))
        self.conn.execute("DELETE FROM chunks WHERE document_id = ? AND version = ?", (document_id, version))

    def _purge_rows(self, document_id: str) -> None:
        self.conn.execute(
            "DELETE FROM chunk_vectors WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)",
            (document_id,))
        self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
