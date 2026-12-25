import logging
import re

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from copilot.api.deps import AdminUser, CurrentUser, LimitersDep, ServicesDep, check_rate
from copilot.api.errors import ApiError
from copilot.api.schemas import DeleteResponse, DocumentList, DocumentOut, ErrorResponse, UploadResponse
from copilot.api.uploads import read_multipart_upload
from copilot.auth import scope_for
from copilot.ingestion.pipeline import sanitize_filename
from copilot.schemas import ACCESS_LEVELS

router = APIRouter(tags=["documents"])
log = logging.getLogger("copilot.api.documents")

_DOC_ID = re.compile(r"^doc_[0-9a-f]{16}$")
_DEPARTMENT = re.compile(r"^[a-z0-9_-]{1,40}$")
_CATEGORY = re.compile(r"^[A-Za-z0-9 _&/.-]{1,60}$")

_UPLOAD_HTTP = {"indexed": 201, "duplicate": 200, "possible_new_version": 409}
_FAILED_HTTP = {"unsupported_type": 415, "too_large": 413, "bad_content": 422, "empty_file": 422, "invalid_metadata": 422,
                "extraction_failed": 422, "not_found": 404, "source_missing": 409, "ingestion_failed": 500}
_SAFE_MESSAGES = {"ingestion_failed": "Indexing failed on the server. The document was not added."}

_UPLOAD_OPENAPI = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": ["file"], "properties": {
        "file": {"type": "string", "format": "binary", "description": "PDF, DOCX or TXT (extensions from config)"},
        "department": {"type": "string", "default": "all"},
        "access_level": {"type": "string", "enum": list(ACCESS_LEVELS), "default": "internal"},
        "category": {"type": "string"},
        "replaces_document_id": {"type": "string", "description": "Create a new version of this document"}}}}}}}

_COLUMNS = ("d.document_id, d.version, d.document_name, d.file_type, d.category, d.department, d.access_level, d.status, "
            "d.page_count, d.chunk_count, d.uploaded_at, d.indexed_at, d.uploaded_by, d.error_message, "
            "d.secrets_redacted, d.flagged_chunks")


def _meta(fields: dict[str, str]) -> dict:
    """Validate the small form fields. Anything unknown is ignored; nothing here can name a user or a role."""
    department = fields.get("department", "all").strip().lower() or "all"
    access_level = fields.get("access_level", "internal").strip().lower() or "internal"
    category = fields.get("category", "").strip() or None
    replaces = fields.get("replaces_document_id", "").strip() or None
    problems = []
    if not _DEPARTMENT.match(department):
        problems.append({"field": "department", "problem": "1-40 characters: letters, digits, '_' or '-'", "type": "invalid"})
    if access_level not in ACCESS_LEVELS:
        problems.append({"field": "access_level", "problem": f"must be one of {', '.join(ACCESS_LEVELS)}", "type": "invalid"})
    if category is not None and not _CATEGORY.match(category):
        problems.append({"field": "category", "problem": "1-60 plain characters", "type": "invalid"})
    if replaces is not None and not _DOC_ID.match(replaces):
        problems.append({"field": "replaces_document_id", "problem": "not a document id", "type": "invalid"})
    if problems:
        raise ApiError(422, "validation_error", "The request is not valid.", details=problems)
    return {"department": department, "access_level": access_level, "category": category, "replaces_document_id": replaces}


@router.post("/documents/upload", response_model=UploadResponse, status_code=201, openapi_extra=_UPLOAD_OPENAPI,
             responses={200: {"model": UploadResponse, "description": "Identical content is already indexed"},
                        409: {"model": UploadResponse, "description": "Same name exists: possible new version"},
                        413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
             summary="Upload and index a document (administrators only; the file is handled in memory only)")
async def upload_document(request: Request, user: AdminUser, services: ServicesDep, limiters: LimitersDep) -> JSONResponse:
    """Role is checked BEFORE the body is read. The file is parsed from the request stream into memory (see uploads.py),
    handed to the ingestion pipeline as bytes, which redacts secrets before anything is stored. Only the sanitized snapshot
    is written to disk."""
    check_rate(limiters.upload, user, "upload")
    settings = services.settings
    parsed = await read_multipart_upload(request, max_file_bytes=settings.max_upload_bytes,
                                         allowed_extensions=settings.upload_allowed_extensions)
    meta = _meta(parsed.fields)

    def ingest():
        with services.guard():
            return services.ingestion.ingest(parsed.data, parsed.filename, uploaded_by=user.user_id, **meta)

    try:
        result = await run_in_threadpool(ingest)
    finally:
        parsed.data = b""                                           # drop our reference to the raw bytes
    code = result.error_code
    http = _UPLOAD_HTTP.get(result.status) or _FAILED_HTTP.get(code or "", 422)
    body = UploadResponse(
        request_id=request.state.request_id, status=result.status, document_id=result.document_id, version=result.version,
        document_name=sanitize_filename(parsed.filename), duplicate=result.status == "duplicate",
        chunk_count=result.chunk_count, secrets_redacted=result.secrets_redacted, flagged_chunks=result.flagged_chunks,
        candidate_document_id=result.candidate_document_id, error_code=code,
        message=_SAFE_MESSAGES.get(code or "", result.message))
    log.info("upload", extra={"event": "upload", "request_id": request.state.request_id, "user": user.user_id,
                              "status": http, "outcome": result.status, "document_id": result.document_id,
                              "chunks": result.chunk_count, "redacted": result.secrets_redacted, "code": code})
    return JSONResponse(body.model_dump(), status_code=http)


@router.get("/documents", response_model=DocumentList, summary="Documents the caller may see")
def list_documents(user: CurrentUser, services: ServicesDep,
                   include_all: bool = Query(False, description="Administrators: also failed and in-progress documents")) -> DocumentList:
    """Visibility is decided by SQLite with the caller's scope (docs/PHASE1_ARCHITECTURE.md §7): employees see public
    documents plus internal ones of their own department or 'all'; it_staff also confidential ones of their department;
    admins see everything. Only indexed (searchable) documents are listed, except for `include_all` by an admin."""
    if include_all and user.role != "admin":
        raise ApiError(403, "forbidden", "Your role is not allowed to do this.")
    if include_all:
        where, params = "d.status != 'deleted'", []
    else:
        where, params = scope_for(user.role, user.department).sql("d")
    with services.guard():
        rows = services.conn.execute(
            f"SELECT {_COLUMNS} FROM documents d WHERE {where} ORDER BY d.uploaded_at DESC, d.document_id, d.version DESC",
            params).fetchall()
    admin = user.role == "admin"
    docs = []
    for r in rows:
        item = dict(r)
        if not admin:                                               # operational details are for administrators
            item.update(uploaded_by=None, error_message=None, secrets_redacted=None, flagged_chunks=None)
        docs.append(DocumentOut(**item))
    return DocumentList(count=len(docs), documents=docs)


@router.delete("/documents/{document_id}", response_model=DeleteResponse, summary="Delete a document (administrators only)")
def delete_document(document_id: str, user: AdminUser, services: ServicesDep, request: Request) -> DeleteResponse:
    """All versions become unsearchable at once; vectors, chunks and the stored sanitized snapshot are then removed."""
    if not _DOC_ID.match(document_id):
        raise ApiError(404, "not_found", "No such document.")
    with services.guard():
        deleted = services.ingestion.delete_document(document_id)
    if not deleted:
        raise ApiError(404, "not_found", "No such document.")
    log.info("delete", extra={"event": "delete", "request_id": request.state.request_id, "user": user.user_id,
                              "document_id": document_id})
    return DeleteResponse(deleted=True, document_id=document_id)
