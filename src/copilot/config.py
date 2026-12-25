"""Centralized configuration: one Settings object, values from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",  # .env also holds keys for later phases (Gemini, Tavily)
    )

    # --- local storage (relative paths are resolved against the project root) ---
    data_dir: Path = Path("data")
    app_db_path: Path = Path("data/app.db")
    faiss_index_dir: Path = Path("data/faiss")
    uploads_dir: Path = Path("data/uploads")
    checkpoints_db_path: Path = Path("data/checkpoints.db")   # LangGraph conversation checkpoints (Phase 5)

    # --- embeddings ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(32, ge=1)

    # --- chunking (word-piece tokens of the embedding model, excluding [CLS]/[SEP]) ---
    chunk_size_tokens: int = Field(250, ge=32)
    chunk_overlap_tokens: int = Field(40, ge=0)
    min_chunk_tokens: int = Field(40, ge=0)

    # --- retrieval (starting values; tuned by the evaluation framework) ---
    dense_top_k: int = Field(15, ge=1)
    bm25_top_k: int = Field(15, ge=1)
    rrf_k: int = Field(60, ge=1)
    rerank_max_candidates: int = Field(25, ge=1)   # fused candidates sent to the cross-encoder
    rerank_top_n: int = Field(5, ge=1)             # evidence passed on to the grader
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = Field(16, ge=1)
    reranker_max_length: int = Field(512, ge=32)
    faiss_overfetch_factor: int = Field(4, ge=1)
    faiss_score_decimals: int = Field(6, ge=2, le=8)
    bm25_cache_max_scopes: int = Field(16, ge=1)

    # --- Gemini (the only LLM provider) ---
    gemini_api_key: SecretStr | None = None         # from the environment / local .env, never from code or chat
    gemini_model: str = "gemini-3.8-flash"          # answer, grading, validation
    gemini_model_classifier: str | None = "gemini-3.5-flash-lite"   # cheap routing/classification (None = gemini_model)
    gemini_timeout_s: float = Field(60.0, gt=0)
    gemini_max_retries: int = Field(3, ge=0, le=8)
    gemini_retry_base_s: float = Field(1.0, ge=0)

    # --- Tavily (external web search) ---
    tavily_api_key: SecretStr | None = None
    tavily_max_results: int = Field(5, ge=1, le=10)
    company_domains: tuple[str, ...] = ("northwind.example", "northwind.com")   # removed from external queries

    # --- agent graph ---
    max_rewrites: int = Field(2, ge=0, le=5)
    max_corrections: int = Field(1, ge=0, le=3)
    audit_store_query_text: bool = True             # False: only a hash and the length of the question are logged

    # --- memory (Phase 5) ---
    history_window_messages: int = Field(10, ge=0, le=50)    # recent thread messages sent to the prompts
    history_store_cap: int = Field(100, ge=2)                # messages kept in a thread's checkpoint (older ones are dropped)
    memory_max_prompt_items: int = Field(8, ge=0, le=20)     # remembered facts put in the answer prompt
    memory_max_per_user: int = Field(50, ge=1)               # active facts per user; new ones are refused beyond this
    memory_fact_max_chars: int = Field(200, ge=20, le=500)

    # --- uploads ---
    max_upload_mb: int = Field(20, ge=1)
    upload_allowed_extensions: tuple[str, ...] = ("pdf", "docx", "txt")

    # --- HTTP API (Phase 6) ---
    api_host: str = "127.0.0.1"
    api_port: int = Field(8000, ge=1, le=65535)
    log_level: str = "INFO"
    api_docs_enabled: bool = True                           # /docs and /openapi.json (demo convenience)
    api_cors_origins: tuple[str, ...] = ()                  # off by default; Phase 7 sets the UI origin here
    api_max_json_bytes: int = Field(65536, ge=1024)         # request body limit for every endpoint except the upload
    api_lock_timeout_s: float = Field(30.0, gt=0)           # how long a request waits for the single worker lock
    api_chat_per_minute: int = Field(20, ge=0)              # per user; 0 turns the limit off
    api_upload_per_minute: int = Field(10, ge=0)
    api_auth_failures_per_minute: int = Field(30, ge=0)     # per client address
    # demo identities: tokens are never in code. Either this variable (JSON list) or a generated, git-ignored file.
    demo_users_json: SecretStr | None = None                # env DEMO_USERS_JSON
    demo_users_file: Path = Path("data/demo_users.json")
    eval_reports_dir: Path = Path("data/eval_reports")
    eval_work_dir: Path = Path("data/eval_work")
    sample_docs_dir: Path = Path("sample_docs")

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def app_db(self) -> Path:
        return self.resolve(self.app_db_path)

    @property
    def checkpoints_db(self) -> Path:
        return self.resolve(self.checkpoints_db_path)

    @property
    def faiss_dir(self) -> Path:
        return self.resolve(self.faiss_index_dir)

    @property
    def uploads(self) -> Path:
        return self.resolve(self.uploads_dir)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def demo_users_path(self) -> Path:
        return self.resolve(self.demo_users_file)

    @property
    def eval_reports(self) -> Path:
        return self.resolve(self.eval_reports_dir)

    @property
    def eval_work(self) -> Path:
        return self.resolve(self.eval_work_dir)

    @property
    def sample_docs(self) -> Path:
        return self.resolve(self.sample_docs_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
