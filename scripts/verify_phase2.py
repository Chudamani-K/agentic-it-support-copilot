r"""Read-only verification of the Phase 2 state in data/ (run in a NEW process to prove persistence).

    python scripts\verify_phase2.py

Checks the SQLite database and the FAISS files written by scripts\ingest_samples.py, then runs a few
dense queries with the real embedding model. It changes nothing except that startup recovery may
repair FAISS/SQLite drift (and reports when it does). Retrieval here is raw nearest-neighbour search:
access-control filtering is Phase 3.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copilot.config import get_settings  # noqa: E402
from copilot.db import connect, get_corpus_version, migrate  # noqa: E402
from copilot.ingestion.embeddings import Embedder  # noqa: E402
from copilot.ingestion.faiss_store import FaissStore  # noqa: E402
from copilot.ingestion.pipeline import IngestionService  # noqa: E402

results: list[bool] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}{(': ' + detail) if detail else ''}")


def main() -> int:
    settings = get_settings()
    check("database file exists", settings.app_db.exists(), str(settings.app_db))
    check("faiss index file exists", (settings.faiss_dir / "index.faiss").exists())
    check("faiss meta file exists", (settings.faiss_dir / "index.meta.json").exists())
    if not results[0]:
        return 1

    conn = connect(settings.app_db)
    migrate(conn)
    embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    store = FaissStore(settings.faiss_dir, embedder.dim, embedder.model_name)
    service = IngestionService(conn, embedder, store, settings)
    load = store.load_or_create()
    check("faiss loaded from disk", load.status == "loaded", f"{load.status} {load.reason}".strip())
    report = service.startup_recovery()
    check("reconcile found nothing to repair", not report.changed and report.missing == 0 and report.extra == 0,
          f"missing={report.missing} extra={report.extra} added={report.added} removed={report.removed} "
          f"rebuilt={report.rebuilt} notes={report.notes}")

    docs = service.list_documents()
    indexed = [d for d in docs if d["status"] == "indexed"]
    check("9 documents indexed", len(indexed) == 9, f"{len(indexed)} indexed, {len(docs)} total")
    check("no failed documents", not [d for d in docs if d["status"] == "failed"],
          str([d["document_name"] for d in docs if d["status"] == "failed"]))

    sql_ids = {r["vector_id"] for r in conn.execute(
        "SELECT v.vector_id FROM chunk_vectors v JOIN chunks c ON c.chunk_id=v.chunk_id "
        "JOIN documents d ON d.document_id=c.document_id AND d.version=c.version WHERE d.status='indexed'")}
    check("FAISS ids == SQLite vector ids of indexed documents", store.ids() == sql_ids,
          f"faiss={store.ntotal} sqlite={len(sql_ids)}")
    check("corpus version recorded", get_corpus_version(conn) >= 9, str(get_corpus_version(conn)))

    tokens = [r["token_count"] for r in conn.execute("SELECT token_count FROM chunks")]
    limit = embedder.max_seq_length - 2
    check(f"no chunk longer than the embedder window ({limit} word-pieces)", max(tokens) <= limit,
          f"chunks={len(tokens)} min/avg/max={min(tokens)}/{sum(tokens) // len(tokens)}/{max(tokens)}")

    text = " ".join(r["text"] for r in conn.execute("SELECT text FROM chunks"))
    check("demo credential is not stored", "Winter#2026" not in text)
    check("redaction marker present", "[REDACTED_SECRET]" in text)
    levels = {r["document_name"]: r["access_level"] for r in conn.execute(
        "SELECT document_name, access_level FROM documents WHERE status='indexed'")}
    check("runbook stored as confidential", levels.get("service_desk_runbook.txt") == "confidential")
    flagged = conn.execute("SELECT COUNT(*) n FROM chunks WHERE flagged_injection=1").fetchone()["n"]
    check("no injection flags in the clean demo corpus", flagged == 0, f"flagged={flagged}")

    queries = [
        ("How do I connect to the company VPN from Windows?", "vpn_connection_guide.txt"),
        ("What does error GC-5003 mean?", "vpn_connection_guide.txt"),
        ("I got a new phone, how do I move my authenticator?", "mfa_guidelines.txt"),
        ("How often do passwords expire?", "password_policy.txt"),
        ("Teams will not sign in", "teams_usage_guidelines.txt"),
        ("How do I rotate the firewall admin credentials?", "service_desk_runbook.txt"),
    ]
    print("\nDense retrieval readiness (raw nearest neighbours, no access filtering yet):")
    for question, expected in queries:
        hits = store.search_raw(embedder.encode([question])[0], 3)
        names = []
        for vector_id, score in hits:
            row = conn.execute(
                "SELECT d.document_name, c.section_title FROM chunk_vectors v JOIN chunks c ON c.chunk_id=v.chunk_id "
                "JOIN documents d ON d.document_id=c.document_id AND d.version=c.version WHERE v.vector_id=?",
                (vector_id,)).fetchone()
            names.append(f"{row['document_name']} [{row['section_title'].split(' › ')[-1]}] {score:.3f}")
        check(f"top-3 contains {expected}", any(expected in n for n in names), f"{question!r} -> {names}")

    failed = results.count(False)
    print(f"\nRESULT: {'ALL CHECKS PASSED' if not failed else f'{failed} CHECK(S) FAILED'} ({len(results)} checks)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
