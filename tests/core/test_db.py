import sqlite3

import pytest

from copilot.db import bump_corpus_version, connect, get_corpus_version, migrate, transaction


def test_migrate_is_idempotent_and_creates_tables(tmp_path):
    conn = connect(tmp_path / "a.db")
    v1 = migrate(conn)
    v2 = migrate(conn)
    assert v1 == v2
    names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"documents", "chunks", "chunk_vectors", "corpus_state", "schema_migrations"} <= names
    assert get_corpus_version(conn) == 0


def test_transaction_rolls_back_on_error(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    with pytest.raises(RuntimeError):
        with transaction(conn):
            bump_corpus_version(conn)
            raise RuntimeError("boom")
    assert get_corpus_version(conn) == 0
    with transaction(conn):
        bump_corpus_version(conn)
    assert get_corpus_version(conn) == 1


def _doc(conn, doc_id, version, sha, status):
    conn.execute(
        "INSERT INTO documents (document_id, version, document_name, content_sha256, file_type, access_level, "
        "status, uploaded_at) VALUES (?,?,?,?,?,?,?,?)",
        (doc_id, version, "n.txt", sha, "txt", "internal", status, "now"),
    )


def test_unique_indexes_enforce_duplicate_and_single_indexed_version(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    _doc(conn, "doc_a", 1, "h1", "indexed")
    with pytest.raises(sqlite3.IntegrityError):      # same content indexed twice
        _doc(conn, "doc_b", 1, "h1", "indexed")
    with pytest.raises(sqlite3.IntegrityError):      # two indexed versions of one document
        _doc(conn, "doc_a", 2, "h2", "indexed")
    _doc(conn, "doc_a", 2, "h2", "processing")       # fine until it is promoted
    _doc(conn, "doc_c", 1, "h1", "failed")           # failed/superseded rows may share a hash


def test_access_level_and_status_are_constrained(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO documents (document_id, version, document_name, content_sha256, file_type, access_level, "
            "status, uploaded_at) VALUES ('d',1,'n','h','txt','secret','indexed','now')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO documents (document_id, version, document_name, content_sha256, file_type, access_level, "
            "status, uploaded_at) VALUES ('d',1,'n','h','txt','internal','active','now')")
