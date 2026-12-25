"""The objects the endpoints share, built once per process.

Concurrency model (docs/PHASE1_ARCHITECTURE.md §17.7, one process): ONE sqlite connection, ONE FAISS index in memory and
ONE agent, all guarded by ONE lock. Every endpoint that touches the database, the index or the agent runs inside
`services.guard()`. Consequences, deliberately accepted for the demo: chats run one at a time, an upload waits for a chat and
the other way round; a request that cannot get the lock within `api_lock_timeout_s` answers 503 `server_busy`. /health uses
its own short-lived read-only connection and never waits. Several uvicorn workers are NOT supported.
"""
import logging
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from copilot.agents.agent import CopilotAgent
from copilot.api.errors import ApiError
from copilot.config import Settings
from copilot.db import connect, migrate
from copilot.ingestion.faiss_store import FaissStore
from copilot.ingestion.pipeline import IngestionService
from copilot.memory.service import MemoryService
from copilot.retrieval.retriever import HybridRetriever

log = logging.getLogger("copilot.api.services")
_DEFAULT: Any = object()


@dataclass
class Services:
    settings: Settings
    conn: sqlite3.Connection
    embedder: Any
    reranker: Any
    store: FaissStore
    ingestion: IngestionService
    retriever: HybridRetriever
    llm: Any
    search: Any
    memory: MemoryService
    agent: CopilotAgent
    eval_runner: Callable[[list[str]], dict] | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    eval_lock: threading.Lock = field(default_factory=threading.Lock)

    @contextmanager
    def guard(self, timeout: float | None = None) -> Iterator[None]:
        wait = self.settings.api_lock_timeout_s if timeout is None else timeout
        if not self.lock.acquire(timeout=wait):
            raise ApiError(503, "server_busy", "The server is busy with another request. Please retry in a few seconds.",
                           headers={"Retry-After": "5"})
        try:
            yield
        finally:
            self.lock.release()

    def close(self) -> None:
        for closer in (self.memory.close, self.conn.close):
            try:
                closer()
            except Exception:                                   # shutting down: nothing useful to do about it
                log.warning("close failed", extra={"event": "close_failed"})


def build_services(settings: Settings, *, embedder: Any = None, reranker: Any = None, llm: Any = None,
                   search: Any = _DEFAULT, eval_runner: Any = _DEFAULT) -> Services:
    """Real models and clients unless a stand-in is passed (the tests pass fakes). Runs the start-up recovery (stuck
    ingests, FAISS reconcile) exactly as scripts/ask.py does. Nothing here calls Gemini or Tavily."""
    if embedder is None:
        from copilot.ingestion.embeddings import Embedder
        embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    if reranker is None:
        from copilot.retrieval.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(settings.reranker_model, settings.reranker_batch_size, settings.reranker_max_length)
        reranker.score("warm up", ["warm up"])             # load the model now, not during the first user's request
    if llm is None:
        from copilot.llm.gemini import GeminiClient
        llm = GeminiClient(settings)
    if search is _DEFAULT:
        from copilot.tools.tavily import TavilySearch
        search = TavilySearch(settings) if settings.tavily_api_key else None
    conn = connect(settings.app_db)
    migrate(conn)
    store = FaissStore(settings.faiss_dir, embedder.dim, embedder.model_name)
    ingestion = IngestionService(conn, embedder, store, settings)
    ingestion.startup_recovery()
    retriever = HybridRetriever(conn, embedder, store, settings, reranker)
    memory = MemoryService(conn, llm, settings)
    agent = CopilotAgent(conn, retriever, llm, search, settings, memory=memory)
    if eval_runner is _DEFAULT:
        from copilot.evaluation.runner import run_offline_retrieval_eval

        def eval_runner(modes: list[str]) -> dict:
            return run_offline_retrieval_eval(settings, embedder, reranker, modes=modes)
    return Services(settings, conn, embedder, reranker, store, ingestion, retriever, llm, search, memory, agent, eval_runner)
