"""One error shape for the whole API, and the mapping from internal exceptions to HTTP.

    {"error": {"code": "<stable machine code>", "message": "<safe text>", "request_id": "<16 hex>", "details": [...]?}}

Rules: a response never contains a stack trace, an exception message from a library or the model provider, a token, or
any value the client sent (validation errors name the field and the problem only). The `request_id` is the same id the
`X-Request-ID` header, the access log and (for /chat) the audit row carry, so a user can quote it to an administrator.
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from copilot.llm.gemini import LLMError
from copilot.memory.conversation import ThreadAccessError


class ApiError(StarletteHTTPException):
    """An expected failure with a stable code. It is an HTTPException on purpose: FastAPI turns any OTHER exception raised
    while it reads a request body into a generic 400, and a 413 from the body-size guard must stay a 413."""

    def __init__(self, status: int, code: str, message: str, *, headers: dict[str, str] | None = None,
                 details: list | None = None) -> None:
        super().__init__(status_code=status, detail=message, headers=headers or None)
        self.status, self.code, self.message = status, code, message
        self.details = details


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def error_response(request: Request, status: int, code: str, message: str, *, headers: dict[str, str] | None = None,
                   details: list | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id_of(request)}
    if details:
        body["details"] = details
    return JSONResponse({"error": body}, status_code=status, headers=headers)


# What a client is told about a model failure. Fixed texts on purpose: the provider's own message is never forwarded.
LLM_MESSAGES = {
    "llm_quota_exhausted": "The AI model's usage quota is exhausted. Please try again later.",
    "llm_rate_limited": "The AI model is rate limited at the moment. Please retry in a minute.",
    "llm_unavailable": "The AI model is temporarily unavailable (high demand). Please retry shortly.",
    "llm_timeout": "The AI model did not answer in time. Please retry.",
    "llm_not_configured": "The AI model is not configured on the server. Please contact an administrator.",
    "llm_invalid_output": "The AI model returned an unusable reply. Please retry.",
    "llm_error": "The AI model failed. Please retry.",
}
_RETRY_AFTER = {"llm_rate_limited": "30", "llm_unavailable": "30", "llm_timeout": "10"}


async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(request, exc.status, exc.code, exc.message, headers=exc.headers or None, details=exc.details)


async def _llm_error(request: Request, exc: LLMError) -> JSONResponse:
    code = exc.code if exc.code in LLM_MESSAGES else "llm_error"
    headers = {"Retry-After": _RETRY_AFTER[code]} if code in _RETRY_AFTER else None
    return error_response(request, exc.http_status, code, LLM_MESSAGES[code], headers=headers)


async def _thread_forbidden(request: Request, exc: ThreadAccessError) -> JSONResponse:
    return error_response(request, 403, "thread_forbidden", "That conversation thread is not yours.")


async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # only where and why: FastAPI's default also echoes the submitted value, which may be a secret
    details = [{"field": ".".join(str(p) for p in e.get("loc", ()) if p != "body"), "problem": e.get("msg", "invalid"),
                "type": e.get("type", "invalid")} for e in exc.errors()][:20]
    return error_response(request, 422, "validation_error", "The request is not valid.", details=details)


_HTTP_CODES = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed",
               409: "conflict", 413: "payload_too_large", 415: "unsupported_media_type", 422: "validation_error",
               429: "rate_limited", 503: "unavailable"}


async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = _HTTP_CODES.get(exc.status_code, "http_error")
    message = {404: "No such resource.", 405: "That method is not allowed here."}.get(exc.status_code, "The request failed.")
    return error_response(request, exc.status_code, code, message, headers=getattr(exc, "headers", None))


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(LLMError, _llm_error)
    app.add_exception_handler(ThreadAccessError, _thread_forbidden)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    # Exception (-> 500) is handled by RequestContextMiddleware, which logs the exception TYPE only
