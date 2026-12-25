"""Pure-ASGI middleware: request id, access log, body-size limit, safe 500s, a few security headers.

Written as plain ASGI (not BaseHTTPMiddleware) so the request body is never buffered or re-read here: the upload endpoint
streams it itself (see uploads.py). The access log line carries no body, no query string, no headers.
"""
import json
import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from copilot.api.errors import ApiError
from copilot.config import Settings

log = logging.getLogger("copilot.api.access")
UPLOAD_PATH = "/documents/upload"
_SECURITY_HEADERS = ((b"x-content-type-options", b"nosniff"), (b"cache-control", b"no-store"),
                     (b"referrer-policy", b"no-referrer"))


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.json_limit = settings.api_max_json_bytes
        self.upload_limit = settings.max_upload_bytes + 1024 * 1024

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex[:16]                          # always server-made: a client cannot choose it
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        status = {"code": 500, "started": False}
        limit = self.upload_limit if scope["path"] == UPLOAD_PATH else self.json_limit

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"], status["started"] = message["status"], True
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                present = {k.lower() for k, _ in headers}
                headers += [(k, v) for k, v in _SECURITY_HEADERS if k not in present]
                message = {**message, "headers": headers}
            await send(message)

        received = {"bytes": 0}

        async def receive_wrapper() -> Message:
            message = await receive()
            if message["type"] == "http.request":
                received["bytes"] += len(message.get("body", b""))
                if received["bytes"] > limit:        # chunked body with no (or a false) Content-Length
                    raise ApiError(413, "payload_too_large", "The request body is too large.")
            return message

        try:
            declared = dict(scope["headers"]).get(b"content-length")
            if declared and declared.isdigit() and int(declared) > limit:
                await self._respond(send_wrapper, request_id, 413, "payload_too_large", "The request body is too large.")
            else:
                await self.app(scope, receive_wrapper, send_wrapper)
        except Exception as exc:                                   # nothing below handled it: a bug. Say nothing about it.
            log.error("unhandled error", extra={"event": "unhandled_error", "request_id": request_id,
                                                "exc_type": type(exc).__name__}, exc_info=False)
            if not status["started"]:
                await self._respond(send_wrapper, request_id, 500, "internal_error",
                                    "Something went wrong on the server. Quote the request id to an administrator.")
        finally:
            principal = scope.get("state", {}).get("principal")
            log.info("request", extra={
                "event": "request", "request_id": request_id, "method": scope["method"], "path": scope["path"],
                "status": status["code"], "duration_ms": round((time.perf_counter() - started) * 1000),
                "user": getattr(principal, "user_id", None), "role": getattr(principal, "role", None)})

    @staticmethod
    async def _respond(send, request_id: str, status: int, code: str, message: str) -> None:
        body = json.dumps({"error": {"code": code, "message": message, "request_id": request_id}}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
