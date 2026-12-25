"""The ONLY module of the UI that talks to the network, and it talks only to the FastAPI backend.

* The bearer token goes into the `Authorization` header and nowhere else: not a URL, not a log line, not an exception
  message, not `repr()`. Redirects are not followed and proxy environment variables are ignored, so the token cannot be
  forwarded to another host.
* Every non-success answer becomes an `ApiClientError` that carries the API's stable `code`, its safe message, its
  `request_id` and `Retry-After`. The UI maps those to friendly text (`messages.py`); the API enforces all permissions.
* A fresh `httpx.Client` is used per call (local calls, nothing to pool), so no state survives between Streamlit reruns.
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from copilot import __version__
from copilot.ui.config import UiConfig

log = logging.getLogger("copilot.ui.api_client")
_DOC_ID = re.compile(r"^doc_[0-9a-f]{16}$")


class ApiClientError(Exception):
    """The API answered with an error (or could not be reached: status 0)."""

    def __init__(self, status: int, code: str, message: str, *, request_id: str | None = None,
                 retry_after: int | None = None, details: list | None = None) -> None:
        super().__init__(f"{status} {code}")            # deliberately NOT the message or anything from the response
        self.status, self.code, self.message = status, code, message
        self.request_id, self.retry_after, self.details = request_id, retry_after, details or []


class ApiUnreachable(ApiClientError):
    def __init__(self) -> None:
        super().__init__(0, "unreachable", "The API could not be reached.")


class ApiTimeout(ApiClientError):
    def __init__(self) -> None:
        super().__init__(0, "timeout", "The API did not answer in time.")


@dataclass(frozen=True)
class Identity:
    user_id: str
    role: str
    department: str


@dataclass(frozen=True)
class UploadResult:
    """The body of POST /documents/upload for every outcome the ingestion pipeline reports (also the failed ones)."""
    http_status: int
    status: str                        # indexed | duplicate | possible_new_version | failed
    document_name: str = ""
    document_id: str | None = None
    version: int | None = None
    duplicate: bool = False
    chunk_count: int = 0
    secrets_redacted: int = 0
    flagged_chunks: int = 0
    candidate_document_id: str | None = None
    error_code: str | None = None
    message: str = ""
    request_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ApiClient:
    def __init__(self, config: UiConfig, token: str | None = None, *, transport: httpx.BaseTransport | None = None) -> None:
        self._config = config
        self._token = token
        self._transport = transport

    def __repr__(self) -> str:
        return f"ApiClient(base_url={self._config.api_base_url!r}, token={'<set>' if self._token else '<none>'})"

    # ------------------------------------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, *, timeout: float | None = None, ok: tuple[int, ...] = (200,),
                 **kwargs: Any) -> tuple[httpx.Response, Any]:
        headers = {"Accept": "application/json", "User-Agent": f"copilot-ui/{__version__}"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        seconds = timeout or self._config.timeout_s
        try:
            with httpx.Client(base_url=self._config.api_base_url, headers=headers, follow_redirects=False,
                              trust_env=False, transport=self._transport,
                              timeout=httpx.Timeout(seconds, connect=min(5.0, seconds))) as http:
                response = http.request(method, path, **kwargs)
        except httpx.TimeoutException:
            log.warning("api timeout", extra={"event": "api_timeout", "path": path})
            raise ApiTimeout() from None
        except httpx.HTTPError:
            log.warning("api unreachable", extra={"event": "api_unreachable", "path": path})
            raise ApiUnreachable() from None
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code in ok and body is not None:
            return response, body
        raise self._error(response, body)

    @staticmethod
    def _error(response: httpx.Response, body: Any) -> ApiClientError:
        err = body.get("error") if isinstance(body, dict) else None
        retry = response.headers.get("retry-after", "")
        retry_after = int(retry) if retry.isdigit() else None
        if isinstance(err, dict):
            return ApiClientError(response.status_code, str(err.get("code") or "error"), str(err.get("message") or ""),
                                  request_id=err.get("request_id") or response.headers.get("x-request-id"),
                                  retry_after=retry_after, details=err.get("details"))
        return ApiClientError(response.status_code, "bad_response", "The API sent an answer the UI could not understand.",
                              request_id=response.headers.get("x-request-id"), retry_after=retry_after)

    @staticmethod
    def _doc(document_id: str) -> str:
        if not _DOC_ID.match(document_id or ""):
            raise ApiClientError(404, "not_found", "No such document.")
        return quote(document_id, safe="")

    # ------------------------------------------------------------------------------------------------ endpoints
    def health(self) -> dict:
        return self._request("GET", "/health", timeout=self._config.health_timeout_s)[1]

    def me(self) -> Identity:
        body = self._request("GET", "/me")[1]
        return Identity(str(body["user_id"]), str(body["role"]), str(body["department"]))

    def chat(self, question: str, thread_id: str | None = None) -> dict:
        payload: dict[str, Any] = {"question": question}
        if thread_id:
            payload["thread_id"] = thread_id
        return self._request("POST", "/chat", json=payload, timeout=self._config.chat_timeout_s)[1]

    def feedback(self, request_id: str, rating: int, comment: str | None = None) -> dict:
        payload: dict[str, Any] = {"request_id": request_id, "rating": rating}
        if comment and comment.strip():
            payload["comment"] = comment.strip()
        return self._request("POST", "/feedback", json=payload, ok=(200, 201))[1]

    def audit(self, request_id: str) -> dict:
        return self._request("GET", f"/audit/{quote(request_id, safe='')}")[1]

    def list_documents(self, include_all: bool = False) -> dict:
        return self._request("GET", "/documents", params={"include_all": "true"} if include_all else None)[1]

    def upload_document(self, filename: str, data: bytes, content_type: str | None = None, *, department: str = "all",
                        access_level: str = "internal", category: str | None = None,
                        replaces_document_id: str | None = None) -> UploadResult:
        """Send the bytes as multipart from memory (nothing is written to disk here). Any answer that carries an ingestion
        status (indexed, duplicate, possible_new_version, failed) is returned as an UploadResult; anything else raises."""
        fields = {"department": department, "access_level": access_level}
        if category:
            fields["category"] = category
        if replaces_document_id:
            fields["replaces_document_id"] = replaces_document_id
        response, body = self._request("POST", "/documents/upload", ok=(200, 201, 404, 409, 413, 415, 422, 500),
                                       data=fields, files={"file": (filename, data, content_type or "application/octet-stream")},
                                       timeout=max(self._config.timeout_s, 120.0))
        if not isinstance(body, dict) or "status" not in body:      # an error-shaped body (e.g. 415 from the reader)
            raise self._error(response, body)
        known = {f for f in UploadResult.__dataclass_fields__ if f not in ("http_status", "extra", "request_id")}
        return UploadResult(http_status=response.status_code, request_id=body.get("request_id"),
                            **{k: v for k, v in body.items() if k in known})

    def delete_document(self, document_id: str) -> dict:
        return self._request("DELETE", f"/documents/{self._doc(document_id)}")[1]

    def memory(self) -> dict:
        return self._request("GET", "/memory")[1]

    def delete_memory(self, memory_id: int) -> dict:
        return self._request("DELETE", f"/memory/{int(memory_id)}")[1]

    def forget(self, *, phrase: str | None = None, everything: bool = False) -> dict:
        payload = {"all": True} if everything else {"phrase": phrase}
        return self._request("POST", "/memory/forget", json=payload)[1]

    def run_evaluation(self, modes: list[str] | None = None) -> dict:
        return self._request("POST", "/evaluation/run", json={"modes": modes} if modes else {},
                             timeout=self._config.eval_timeout_s)[1]

    def reconcile(self) -> dict:
        return self._request("POST", "/admin/reconcile")[1]
