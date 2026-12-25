r"""Ingest the demo corpus (sample_docs/) with the real embedding model, then print a summary.

Run from the project root, inside the virtual environment:
    python scripts\ingest_samples.py
Safe to re-run: identical files are reported as duplicates and not re-indexed.
Uses data/ under the project root (SQLite database, FAISS index, stored uploads).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copilot.config import get_settings  # noqa: E402
from copilot.db import connect, migrate  # noqa: E402
from copilot.ingestion.embeddings import Embedder  # noqa: E402
from copilot.ingestion.faiss_store import FaissStore  # noqa: E402
from copilot.ingestion.pipeline import IngestionService  # noqa: E402


def main() -> int:
    settings = get_settings()
    conn = connect(settings.app_db)
    migrate(conn)
    embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    store = FaissStore(settings.faiss_dir, embedder.dim, embedder.model_name)
    service = IngestionService(conn, embedder, store, settings)

    report = service.startup_recovery()
    print(f"startup: faiss vectors={store.ntotal} reconcile added={report.added} removed={report.removed} "
          f"rebuilt={report.rebuilt}")
    for note in report.notes:
        print(f"  recovery note: {note}")

    manifest = json.loads((ROOT / "sample_docs" / "manifest.json").read_text(encoding="utf-8"))
    failures = 0
    for entry in manifest:
        path = ROOT / "sample_docs" / entry["file"]
        result = service.ingest(
            path.read_bytes(), path.name, category=entry["category"], department=entry["department"],
            access_level=entry["access_level"], uploaded_by="sample-loader",
        )
        print(f"{result.status:<22} {path.name:<28} chunks={result.chunk_count:<3} "
              f"redacted={result.secrets_redacted} {result.message if result.status != 'indexed' else ''}")
        failures += result.status == "failed"

    print()
    for doc in service.list_documents():
        print(f"{doc['document_id']} v{doc['version']} {doc['status']:<10} {doc['access_level']:<12} "
              f"{doc['department']:<4} chunks={doc['chunk_count']} {doc['document_name']}")
    tokens = [r["token_count"] for r in conn.execute(
        "SELECT c.token_count FROM chunks c JOIN documents d ON d.document_id=c.document_id AND d.version=c.version "
        "WHERE d.status='indexed'")]
    if tokens:
        print(f"\nindexed chunks: {len(tokens)}, tokens min/avg/max = {min(tokens)}/{sum(tokens)//len(tokens)}/{max(tokens)}"
              f" (embedder reads at most {embedder.max_seq_length - 2} word-pieces plus 2 special tokens)")
    print(f"faiss vectors: {store.ntotal}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
