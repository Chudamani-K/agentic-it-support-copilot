import sqlite3
from pathlib import Path

from fastapi import APIRouter, Request

from copilot import __version__
from copilot.api.deps import CurrentUser
from copilot.api.schemas import HealthResponse, MeResponse

router = APIRouter(tags=["health"])


def _key_set(secret) -> bool:
    return bool(secret is not None and secret.get_secret_value().strip())


@router.get("/health", response_model=HealthResponse, summary="Liveness and basic state (no authentication, no secrets)")
def health(request: Request) -> HealthResponse:
    """Booleans and counts only. Uses its own short-lived read-only connection, so it answers even while a chat holds
    the worker lock."""
    settings = request.app.state.settings
    services = getattr(request.app.state, "services", None)
    db_ok, schema, docs, chunks = False, None, None, None
    try:
        conn = sqlite3.connect(Path(settings.app_db).as_uri() + "?mode=ro", uri=True, timeout=1.0)
        try:
            schema = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
            docs = conn.execute("SELECT COUNT(*) FROM documents WHERE status = 'indexed'").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks c JOIN documents d ON d.document_id = c.document_id "
                                  "AND d.version = c.version WHERE d.status = 'indexed'").fetchone()[0]
            db_ok = True
        finally:
            conn.close()
    except sqlite3.Error:
        pass
    return HealthResponse(
        status="ok" if db_ok and services is not None else "degraded", version=__version__, auth_mode="demo-bearer-token",
        db_ok=db_ok, schema_version=schema, documents_indexed=docs, chunks=chunks,
        faiss_vectors=None if services is None else services.store.ntotal,
        memory_enabled=services is not None and services.agent.memory is not None,
        gemini_key_configured=_key_set(settings.gemini_api_key), tavily_key_configured=_key_set(settings.tavily_api_key))


@router.get("/me", response_model=MeResponse, summary="Who the bearer token belongs to")
def me(user: CurrentUser) -> MeResponse:
    return MeResponse(user_id=user.user_id, role=user.role, department=user.department)
