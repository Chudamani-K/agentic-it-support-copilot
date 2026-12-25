"""SQLite access: connection settings, numbered migrations, and a transaction helper.

Plain sqlite3 on purpose (no ORM). SQLite is the source of truth for documents, chunks,
versions, access levels, and the stored embeddings (the FAISS file is a rebuildable cache).
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

MIGRATIONS: list[tuple[int, str, str]] = [
    (
        1,
        "documents, chunks, chunk_vectors, corpus_state",
        """
        CREATE TABLE documents (
          document_id TEXT NOT NULL,
          version INTEGER NOT NULL,
          document_name TEXT NOT NULL,
          content_sha256 TEXT NOT NULL,
          file_type TEXT NOT NULL,
          category TEXT,
          department TEXT NOT NULL DEFAULT 'all',
          access_level TEXT NOT NULL CHECK (access_level IN ('public','internal','confidential')),
          status TEXT NOT NULL CHECK (status IN
            ('pending','processing','indexed','failed','superseded','deleted')),
          error_message TEXT,
          page_count INTEGER,
          chunk_count INTEGER,
          secrets_redacted INTEGER NOT NULL DEFAULT 0,
          flagged_chunks INTEGER NOT NULL DEFAULT 0,
          chunk_size INTEGER,
          chunk_overlap INTEGER,
          embedding_model TEXT,
          source_path TEXT,
          reindex_of INTEGER,
          uploaded_by TEXT,
          uploaded_at TEXT NOT NULL,
          indexed_at TEXT,
          PRIMARY KEY (document_id, version)
        );
        CREATE INDEX idx_docs_hash ON documents(content_sha256);
        CREATE INDEX idx_docs_status ON documents(status);
        -- identical content cannot be indexed twice (duplicate detection)
        CREATE UNIQUE INDEX uq_docs_indexed_hash ON documents(content_sha256) WHERE status = 'indexed';
        -- at most one searchable version per logical document
        CREATE UNIQUE INDEX uq_docs_one_indexed_version ON documents(document_id) WHERE status = 'indexed';

        CREATE TABLE chunks (
          chunk_id TEXT PRIMARY KEY,
          document_id TEXT NOT NULL,
          version INTEGER NOT NULL,
          chunk_index INTEGER NOT NULL,
          page_number INTEGER,
          section_title TEXT,
          text TEXT NOT NULL,
          token_count INTEGER NOT NULL,
          flagged_injection INTEGER NOT NULL DEFAULT 0,
          secrets_redacted INTEGER NOT NULL DEFAULT 0,
          FOREIGN KEY (document_id, version) REFERENCES documents(document_id, version)
        );
        CREATE INDEX idx_chunks_doc ON chunks(document_id, version);

        -- Maps FAISS integer ids to chunks and keeps embeddings, so the FAISS file is a rebuildable cache.
        CREATE TABLE chunk_vectors (
          vector_id INTEGER PRIMARY KEY AUTOINCREMENT,   -- AUTOINCREMENT: ids are never reused
          chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(chunk_id),
          embedding BLOB NOT NULL,                       -- float32 little-endian, L2-normalized
          embedding_model TEXT NOT NULL
        );

        -- Bumped in the same transaction as any change to searchable content (cache invalidation).
        CREATE TABLE corpus_state (
          id INTEGER PRIMARY KEY CHECK (id = 1),
          version INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO corpus_state (id, version) VALUES (1, 0);
        """,
    ),
    (
        2,
        "audit_log",
        """
        -- One row per chat request. Holds ids, decisions and counts only: never document text, memory values or secrets.
        CREATE TABLE audit_log (
          request_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL,
          role TEXT,
          department TEXT,
          thread_id TEXT,
          created_at TEXT NOT NULL,
          query_text TEXT,                 -- redacted and truncated, or a hash when AUDIT_STORE_QUERY_TEXT=false
          route TEXT,                      -- classifier route, or 'credential_gate'
          credential_rule TEXT,            -- name of the gate rule that fired (never the message)
          retrieval_mode TEXT,
          grade_verdict TEXT,
          rewrite_count INTEGER,
          external_decision TEXT,
          external_query_sanitized TEXT,
          validation_result TEXT,
          correction_count INTEGER,
          outcome TEXT NOT NULL,           -- answered | abstained | refused | error
          abstain_reason TEXT,
          llm_calls INTEGER,
          input_tokens INTEGER,
          output_tokens INTEGER,
          latency_ms INTEGER,
          error TEXT,
          trace_json TEXT                  -- node names, decisions, chunk ids and scores; no text
        );
        CREATE INDEX idx_audit_user ON audit_log(user_id, created_at);
        """,
    ),
    (
        3,
        "user_memories, user_memory_history",
        """
        -- Long-term facts a user stated about themselves. Every read and write is scoped by user_id taken from the
        -- authenticated caller, never from message text. A correction marks the old row 'superseded' (text kept for
        -- the correction audit); 'forget' marks it 'deleted' AND erases the text.
        CREATE TABLE user_memories (
          memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
          user_id TEXT NOT NULL,
          category TEXT NOT NULL,
          text TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status IN ('active','superseded','deleted')),
          source_thread_id TEXT,
          source_request_id TEXT,
          superseded_by INTEGER,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );
        CREATE INDEX idx_memories_user ON user_memories(user_id, status);

        -- Change log. Rows for deletions carry no text.
        CREATE TABLE user_memory_history (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          user_id TEXT NOT NULL,
          memory_id INTEGER NOT NULL,
          action TEXT NOT NULL,            -- add | supersede | delete
          old_text TEXT,
          new_text TEXT,
          request_id TEXT,
          changed_at TEXT NOT NULL
        );
        CREATE INDEX idx_memory_history_user ON user_memory_history(user_id, memory_id);
        """,
    ),
    (
        4,
        "audit_log memory columns",
        """
        -- Counts and an action label only: never memory values.
        ALTER TABLE audit_log ADD COLUMN memory_used INTEGER;
        ALTER TABLE audit_log ADD COLUMN memory_written INTEGER;
        ALTER TABLE audit_log ADD COLUMN memory_action TEXT;
        """,
    ),
    (
        5,
        "feedback",
        """
        -- Thumbs up/down (+1 / -1) and an optional redacted comment on one of the user's own answers (Phase 6).
        -- One row per (user, request): sending feedback again for the same answer updates it.
        CREATE TABLE feedback (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          request_id TEXT NOT NULL,
          user_id TEXT NOT NULL,
          rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
          comment TEXT,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX uq_feedback_user_request ON feedback(user_id, request_id);
        CREATE INDEX idx_feedback_request ON feedback(request_id);
        """,
    ),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | str) -> sqlite3.Connection:
    """Open a connection in autocommit mode (we manage transactions explicitly)."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN IMMEDIATE ... COMMIT, or ROLLBACK if the block raises."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def migrate(conn: sqlite3.Connection) -> int:
    """Apply any migrations that have not run yet. Returns the schema version."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version INTEGER PRIMARY KEY, description TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    applied = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations")}
    for version, description, sql in MIGRATIONS:
        if version in applied:
            continue
        with transaction(conn):
            for statement in _split_statements(sql):
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                (version, description, utc_now()),
            )
    return max(v for v, _, _ in MIGRATIONS)


def _split_statements(script: str) -> list[str]:
    """Split a migration script on ';' (our scripts contain no ';' inside strings)."""
    lines = [ln.split("--", 1)[0] for ln in script.splitlines()]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def get_corpus_version(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT version FROM corpus_state WHERE id = 1").fetchone()["version"]


def bump_corpus_version(conn: sqlite3.Connection) -> None:
    """Call inside the same transaction that changes searchable content."""
    conn.execute("UPDATE corpus_state SET version = version + 1 WHERE id = 1")
