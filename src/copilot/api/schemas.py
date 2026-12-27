"""Request and response models. Requests carry NO identity: user id, role and department come from the bearer token only
(an extra `user_id` or `role` field in a body is ignored, never read)."""
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from copilot.memory.conversation import validate_thread_id


# ---------------------------------------------------------------------------------------------------- common
class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


# ---------------------------------------------------------------------------------------------------- health / me
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    auth_mode: str
    db_ok: bool
    schema_version: int | None
    documents_indexed: int | None
    chunks: int | None
    faiss_vectors: int | None
    memory_enabled: bool
    gemini_key_configured: bool           # a boolean only: the key itself never leaves the server
    tavily_key_configured: bool


class MeResponse(BaseModel):
    user_id: str
    role: str
    department: str


# ---------------------------------------------------------------------------------------------------- chat
class ChatRequest(BaseModel):
    # `message` is accepted as an alias of `question`: the original request shape was `POST /chat {thread_id, message}`
    question: str = Field(min_length=1, max_length=2000, validation_alias=AliasChoices("question", "message"))
    thread_id: str | None = Field(default=None, max_length=64, description="Continue a conversation; scoped to the caller")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v

    @field_validator("thread_id")
    @classmethod
    def _thread(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            return validate_thread_id(v)
        except ValueError as exc:
            raise ValueError(str(exc)) from None


class Citation(BaseModel):
    model_config = ConfigDict(extra="allow")        # internal: document/section/page/chunk_id; web: url/title; memory: memory_id
    id: str
    source_type: str | None = None


class UsageOut(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class MemoryOut(BaseModel):
    used: int = 0
    written: int = 0
    action: str | None = None


class ChatResponse(BaseModel):
    request_id: str
    thread_id: str | None
    outcome: Literal["answered", "abstained", "refused"]
    answer: str
    abstain_reason: str | None
    citations: list[Citation]
    usage: UsageOut
    memory: MemoryOut
    models: list[str] = Field(description="Gemini models that served this request, from the trace")


# ---------------------------------------------------------------------------------------------------- documents
class UploadResponse(BaseModel):
    request_id: str
    status: Literal["indexed", "duplicate", "possible_new_version", "failed"]
    document_id: str | None = None
    version: int | None = None
    document_name: str
    duplicate: bool = False
    chunk_count: int = 0
    secrets_redacted: int = 0
    flagged_chunks: int = 0
    candidate_document_id: str | None = None
    error_code: str | None = None
    message: str = ""


class DocumentOut(BaseModel):
    document_id: str
    version: int
    document_name: str
    file_type: str
    category: str | None
    department: str
    access_level: str
    status: str
    page_count: int | None
    chunk_count: int | None
    uploaded_at: str
    indexed_at: str | None
    # administrators only (None for everyone else)
    uploaded_by: str | None = None
    error_message: str | None = None
    secrets_redacted: int | None = None
    flagged_chunks: int | None = None


class DocumentList(BaseModel):
    count: int
    documents: list[DocumentOut]


class DeleteResponse(BaseModel):
    deleted: bool
    document_id: str


# ---------------------------------------------------------------------------------------------------- feedback
class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=40)
    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    id: int
    request_id: str
    rating: int
    comment: str | None
    updated: bool


# ---------------------------------------------------------------------------------------------------- memory
class MemoryFactOut(BaseModel):
    id: int
    position: int
    category: str
    text: str
    created_at: str
    updated_at: str


class MemoryList(BaseModel):
    count: int
    facts: list[MemoryFactOut]


class MemoryDeleteResponse(BaseModel):
    deleted: int


class ForgetRequest(BaseModel):
    phrase: str | None = Field(default=None, min_length=3, max_length=120, description="Delete the best-matching fact(s)")
    all: bool = Field(default=False, description="Delete every saved fact about the caller")


class ForgetResponse(BaseModel):
    deleted: int
    message: str


# ---------------------------------------------------------------------------------------------------- audit / evaluation / admin
class AuditOut(BaseModel):
    request_id: str
    user_id: str
    role: str | None
    department: str | None
    thread_id: str | None
    created_at: str
    query_text: str | None
    route: str | None
    credential_rule: str | None
    retrieval_mode: str | None
    grade_verdict: str | None
    rewrite_count: int | None
    external_decision: str | None
    external_query_sanitized: str | None
    validation_result: str | None
    correction_count: int | None
    outcome: str
    abstain_reason: str | None
    llm_calls: int | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int | None
    error: str | None
    memory_used: int | None
    memory_written: int | None
    memory_action: str | None
    trace: list[dict[str, Any]]


class EvaluationRequest(BaseModel):
    modes: list[Literal["dense", "bm25", "hybrid", "hybrid_rerank"]] | None = Field(
        default=None, description="Retrieval modes to compare (default: all four). No LLM is called.")


class EvaluationResponse(BaseModel):
    run_id: str
    kind: Literal["retrieval"] = "retrieval"
    n_questions: int
    acl_leaks: int
    modes: dict[str, dict[str, Any]]
    runtime_s: float
    report_files: list[str]
    note: str


class ReconcileResponse(BaseModel):
    expected: int
    actual: int
    missing: int
    extra: int
    added: int
    removed: int
    rebuilt: bool
    needs_reindex_all: bool
    notes: list[str]
    duration_ms: int
