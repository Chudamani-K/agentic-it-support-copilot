"""A complete ingestion stack rooted in a temp directory (shared by many tests)."""
from __future__ import annotations

from copilot.config import Settings
from copilot.db import connect, migrate
from copilot.ingestion.faiss_store import FaissStore
from copilot.ingestion.pipeline import IngestionService
from fakes import FakeEmbedder


def make_settings(tmp_path, **overrides) -> Settings:
    values = dict(
        data_dir=tmp_path / "data",
        app_db_path=tmp_path / "data" / "app.db",
        faiss_index_dir=tmp_path / "data" / "faiss",
        uploads_dir=tmp_path / "data" / "uploads",
        chunk_size_tokens=64,
        chunk_overlap_tokens=10,
        min_chunk_tokens=8,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


class Env:
    """A complete ingestion stack rooted in a temp directory. `restart()` simulates an app restart."""

    def __init__(self, tmp_path, embedder=None, **overrides) -> None:
        self.tmp_path = tmp_path
        self.settings = make_settings(tmp_path, **overrides)
        self.embedder = embedder or FakeEmbedder()
        self.start()

    def start(self) -> None:
        self.conn = connect(self.settings.app_db)
        migrate(self.conn)
        self.store = FaissStore(self.settings.faiss_dir, self.embedder.dim, self.embedder.model_name)
        self.service = IngestionService(self.conn, self.embedder, self.store, self.settings)
        self.report = self.service.startup_recovery()

    def restart(self) -> None:
        self.conn.close()
        self.start()
