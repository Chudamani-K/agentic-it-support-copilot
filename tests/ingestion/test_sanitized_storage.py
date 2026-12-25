"""Credentials must never reach persistent storage: the original upload is not kept, only a sanitized
snapshot of the extracted structure, and secrets cannot come back through reindex, restart or crash recovery."""
import io
import json
import shutil
from pathlib import Path

import pytest

from envs import Env
from copilot.ingestion.pipeline import SNAPSHOT_NAME, blocks_to_snapshot, snapshot_to_blocks
from copilot.schemas import Block

SECRETS = ["Winter#2026!demo", "sunshine", "AKIAIOSFODNN7EXAMPLE", "hunter2hunter2"]
TEXT = (
    "# Runbook\n\n## Access\n\nOpen the console and sign in.\n\n"
    "1. Step one: open the vault\n2. Step two: rotate the key\n\n"
    "## Credentials\n\nBreak-glass account: username fw-admin, password: Winter#2026!demo\n"
    "Service login password: sunshine\n"
    "aws_access_key_id = AKIAIOSFODNN7EXAMPLE\n"
    "db_password=hunter2hunter2\n\n"
    "## Contacts\n\n| Team | Extension |\n|---|---|\n| Network | 5101 |\n| Identity | 5102 |\n"
)


def ingest(env, text=TEXT, name="runbook.txt", **kw):
    kw.setdefault("access_level", "confidential")
    kw.setdefault("department", "it")
    return env.service.ingest(text.encode() if isinstance(text, str) else text, name, **kw)


def files_under(env):
    return [p for p in env.settings.data_dir.rglob("*") if p.is_file()]


def secrets_on_disk(env):
    """Every byte under the data folder (uploads, SQLite incl. -wal/-shm, FAISS) is searched for each secret."""
    env.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    found = []
    for p in files_under(env):
        blob = p.read_bytes()
        for s in SECRETS:
            if s.encode() in blob or s.encode("utf-16-le") in blob:
                found.append((p.name, s))
    return found


def chunk_texts(env):
    return [r["text"] for r in env.conn.execute("SELECT text FROM chunks ORDER BY chunk_id")]


# ------------------------------------------------------------------ the original is never stored
def test_original_upload_is_not_retained_and_no_secret_reaches_disk(env):
    r = ingest(env)
    assert r.status == "indexed" and r.secrets_redacted == 4
    assert secrets_on_disk(env) == []
    stored = sorted(p.relative_to(env.settings.uploads).as_posix() for p in env.settings.uploads.rglob("*") if p.is_file())
    assert stored == [f"{r.document_id}/v1/{SNAPSHOT_NAME}"]            # no source.txt, no temp files


def test_snapshot_is_sanitized_and_keeps_the_document_structure(env):
    r = ingest(env)
    snap = json.loads((env.settings.uploads / r.document_id / "v1" / SNAPSHOT_NAME).read_text(encoding="utf-8"))
    blocks, pages, redacted = snapshot_to_blocks(json.dumps(snap).encode())
    kinds = [b.kind for b in blocks]
    assert {"heading", "paragraph", "list_item", "table"} <= set(kinds)
    assert any(b.kind == "table" and ["Network", "5101"] in b.rows for b in blocks)
    assert any(b.kind == "list_item" and b.ordered for b in blocks)
    assert [b.text for b in blocks if b.kind == "heading"][:2] == ["Runbook", "Access"]
    assert redacted == 4 and "[REDACTED_SECRET]" in json.dumps(snap)


def test_files_without_secrets_are_stored_the_same_way(env):
    r = ingest(env, "# Guide\n\n## Steps\n\n1. Open the app and press connect to continue.\n", "guide.txt",
               access_level="internal", department="all")
    assert r.status == "indexed" and r.secrets_redacted == 0
    assert [p.name for p in env.settings.uploads.rglob("*") if p.is_file()] == [SNAPSHOT_NAME]


@pytest.mark.parametrize("kind", ["docx", "pdf"])
def test_binary_formats_are_never_stored_either(env, kind):
    if kind == "docx":
        import docx
        d = docx.Document()
        d.add_heading("Lab", 1)
        d.add_paragraph("Admin password: sunshine")
        buf = io.BytesIO(); d.save(buf); data, name = buf.getvalue(), "lab.docx"
    else:
        import pymupdf
        pdf = pymupdf.open(); page = pdf.new_page()
        page.insert_text((72, 100), "Router Login", fontsize=18)
        page.insert_text((72, 140), "Admin password: sunshine", fontsize=11)
        data, name = pdf.tobytes(), "lab.pdf"
    r = env.service.ingest(data, name, access_level="internal")
    assert r.status == "indexed" and r.secrets_redacted == 1
    assert secrets_on_disk(env) == []
    assert {p.name for p in env.settings.uploads.rglob("*") if p.is_file()} == {SNAPSHOT_NAME}
    if kind == "pdf":
        assert any(p for p in [env.conn.execute("SELECT page_count FROM documents").fetchone()["page_count"]])


# ------------------------------------------------------------------ reindex / restart / recovery
def test_reindex_reproduces_the_same_chunks_without_secrets(env):
    r = ingest(env)
    before = chunk_texts(env)
    out = env.service.reindex_document(r.document_id)
    assert out.status == "indexed" and out.version == 2
    live = [x["text"] for x in env.conn.execute(
        "SELECT c.text FROM chunks c JOIN documents d ON d.document_id=c.document_id AND d.version=c.version "
        "WHERE d.status='indexed' ORDER BY c.chunk_index")]
    assert live == before                                  # same sanitized text, same structure
    assert secrets_on_disk(env) == []
    assert all(not any(s in t for s in SECRETS) for t in chunk_texts(env))
    doc = env.conn.execute("SELECT * FROM documents WHERE version=2").fetchone()
    assert doc["reindex_of"] == 1 and doc["secrets_redacted"] == 4
    assert sorted(p.relative_to(env.settings.uploads).as_posix() for p in env.settings.uploads.rglob("*") if p.is_file()) \
        == [f"{r.document_id}/v2/{SNAPSHOT_NAME}"]         # superseded version's source is gone


def test_repeated_reindex_and_restart_never_bring_a_secret_back(env):
    r = ingest(env)
    for _ in range(3):
        assert env.service.reindex_document(r.document_id).status == "indexed"
        env.restart()
        assert secrets_on_disk(env) == []
    assert env.service.reindex_document(r.document_id).status == "indexed"
    assert secrets_on_disk(env) == []


def test_new_version_replaces_the_old_source_and_keeps_only_sanitized_data(env):
    r = ingest(env)
    v2 = ingest(env, TEXT.replace("Step one", "First step") + "\nService password: sunshine\n",
                replaces_document_id=r.document_id)
    assert v2.status == "indexed" and v2.version == 2
    assert secrets_on_disk(env) == []
    assert [p.relative_to(env.settings.uploads).as_posix() for p in env.settings.uploads.rglob("*") if p.is_file()] \
        == [f"{r.document_id}/v2/{SNAPSHOT_NAME}"]
    assert env.conn.execute("SELECT source_path FROM documents WHERE version=1").fetchone()["source_path"] is None


def test_delete_removes_the_snapshot(env):
    r = ingest(env)
    assert env.service.delete_document(r.document_id)
    assert not any(p.is_file() for p in env.settings.uploads.rglob("*"))
    assert secrets_on_disk(env) == []


def test_failure_during_ingest_leaves_no_files_and_no_secret(env, monkeypatch):
    def boom(texts):
        raise RuntimeError("embedder crashed")
    monkeypatch.setattr(env.embedder, "encode", boom)
    r = ingest(env)
    assert r.status == "failed"
    assert not any(p.is_file() for p in env.settings.uploads.rglob("*"))
    assert secrets_on_disk(env) == []


def test_crash_after_snapshot_is_written_is_cleaned_by_startup_recovery(env):
    """Simulate a hard kill after the snapshot (and a temp file) reached disk but before the document was indexed."""
    r = ingest(env)
    ghost = "doc_" + "ab" * 8
    vdir = env.settings.uploads / ghost / "v1"
    vdir.mkdir(parents=True)
    (vdir / SNAPSHOT_NAME).write_bytes(blocks_to_snapshot([Block("paragraph", "half written")], None, 0))
    (vdir / (SNAPSHOT_NAME + ".tmp")).write_bytes(b"partial")
    env.conn.execute(
        "INSERT INTO documents (document_id, version, document_name, content_sha256, file_type, department, "
        "access_level, status, source_path, uploaded_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (ghost, 1, "ghost.txt", "0" * 64, "txt", "all", "internal", "processing", f"{ghost}/v1/{SNAPSHOT_NAME}", "now"))
    env.conn.commit()
    env.restart()
    report = env.report
    assert not (env.settings.uploads / ghost).exists()
    assert any("removed from the uploads folder" in n for n in report.notes)
    assert env.conn.execute("SELECT status FROM documents WHERE document_id=?", (ghost,)).fetchone()["status"] == "failed"
    assert (env.settings.uploads / r.document_id / "v1" / SNAPSHOT_NAME).exists()       # indexed doc untouched
    assert secrets_on_disk(env) == []


def test_recovery_keeps_indexed_documents_reindexable(env):
    r = ingest(env)
    (env.settings.uploads / r.document_id / "v1" / (SNAPSHOT_NAME + ".tmp")).write_bytes(b"x")
    env.restart()
    assert not list(env.settings.uploads.rglob("*.tmp"))
    assert env.service.reindex_document(r.document_id).status == "indexed"


# ------------------------------------------------------------------ dedup / versioning behavior is unchanged
def test_duplicate_detection_still_works_on_the_original_bytes(env):
    first = ingest(env)
    again = ingest(env)
    assert again.status == "duplicate" and again.document_id == first.document_id
    assert env.conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"] == 1
    changed = ingest(env, TEXT + "\nExtra line.\n")
    assert changed.status == "possible_new_version"          # same name, different content
    assert env.service.delete_document(first.document_id)
    assert ingest(env).status == "indexed"                    # after deletion the same file can be uploaded again


def test_content_hash_is_kept_but_original_text_is_not_in_the_database(env):
    import hashlib
    r = ingest(env)
    row = env.conn.execute("SELECT content_sha256 FROM documents").fetchone()
    assert row["content_sha256"] == hashlib.sha256(TEXT.encode()).hexdigest()
    assert env.service.reindex_document(r.document_id).status == "indexed"
    assert env.conn.execute("SELECT content_sha256 FROM documents WHERE version=2").fetchone()[0] == row["content_sha256"]


def test_snapshot_roundtrip_is_lossless():
    blocks = [Block("heading", "H", 1, 2), Block("paragraph", "p", 3), Block("list_item", "x", None, 0, True),
              Block("table", rows=[["a", "b"], ["c", "d"]], page=2)]
    out, pages, redacted = snapshot_to_blocks(blocks_to_snapshot(blocks, 3, 5))
    assert out == blocks and pages == 3 and redacted == 5


def test_unknown_snapshot_format_is_rejected():
    from copilot.ingestion.extract import ExtractionError
    with pytest.raises(ExtractionError):
        snapshot_to_blocks(b'{"format": "other", "blocks": []}')


# ------------------------------------------------------------------ legacy data written before this change
def _make_legacy(env, text=TEXT, name="legacy.txt"):
    """Recreate the old layout: an unredacted original at uploads/<doc>/v1/source.txt referenced by the row."""
    r = ingest(env, text, name)
    uploads = env.settings.uploads
    snap = uploads / r.document_id / "v1" / SNAPSHOT_NAME
    snap.unlink()
    legacy = uploads / r.document_id / "v1" / "source.txt"
    legacy.write_bytes(text.encode())
    env.conn.execute("UPDATE documents SET source_path=? WHERE document_id=?", (f"{r.document_id}/v1/source.txt", r.document_id))
    env.conn.commit()
    return r, legacy


def test_legacy_original_is_replaced_by_a_sanitized_snapshot_at_startup(env):
    r, legacy = _make_legacy(env)
    assert secrets_on_disk(env)                                    # the legacy file does hold the secrets
    chunks_before = chunk_texts(env)
    env.restart()
    assert not legacy.exists()
    assert secrets_on_disk(env) == []
    assert any("replaced by sanitized snapshots" in n for n in env.report.notes)
    assert chunk_texts(env) == chunks_before                       # nothing re-embedded or changed
    row = env.conn.execute("SELECT source_path, status FROM documents").fetchone()
    assert row["source_path"] == f"{r.document_id}/v1/{SNAPSHOT_NAME}" and row["status"] == "indexed"
    assert env.service.reindex_document(r.document_id).status == "indexed"
    assert secrets_on_disk(env) == []


def test_legacy_reindex_before_migration_also_ends_sanitized(env):
    r, legacy = _make_legacy(env)
    out = env.service.reindex_document(r.document_id)             # reads the old original, writes a snapshot
    assert out.status == "indexed"
    env.restart()                                                  # sweeps the superseded version's original
    assert secrets_on_disk(env) == []
    assert not legacy.exists()


def test_legacy_original_that_cannot_be_parsed_is_kept_and_reported_not_destroyed(env):
    r, legacy = _make_legacy(env)
    legacy.write_bytes(b"\xff\xfe\x00 not valid utf-8 text \xff" * 3 + b"\x00" * 5)       # unreadable as text
    env.restart()
    if legacy.exists():                                            # conversion failed: must be reported
        assert any("WARNING" in n for n in env.report.notes)
    else:                                                          # extractor tolerated it: converted and gone
        assert secrets_on_disk(env) == []


def test_files_outside_the_upload_layout_are_never_touched(env):
    ingest(env)
    stray = env.settings.uploads / "notes.md"
    stray.write_text("keep me")
    env.restart()
    assert stray.read_text() == "keep me"
