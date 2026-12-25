"""Friendly text for API errors. Pure functions (no Streamlit): the pages render what these return.

The API's own messages are already safe and fixed, but they are written for developers. Here every stable `code` gets a
sentence for the person using the UI; unknown codes fall back to the status class. The request id is always appended so the
user can quote it to an administrator.
"""
from dataclasses import dataclass

from copilot.ui.api_client import ApiClientError

# code -> (headline, advice)
_BY_CODE: dict[str, tuple[str, str]] = {
    "unauthorized": ("Your sign-in is no longer valid.", "Please sign in again with a current token."),
    "forbidden": ("Your role is not allowed to do that.", "Ask an administrator if you need access."),
    "thread_forbidden": ("That conversation belongs to someone else.", "Start a new chat."),
    "not_found": ("That item was not found.", "It may have been deleted, or it is not yours."),
    "validation_error": ("Some of what you entered is not valid.", "Check the fields below and try again."),
    "payload_too_large": ("That is too large to send.", "Try a smaller request."),
    "too_large": ("That file is larger than the server allows.", "Upload a smaller file."),
    "unsupported_type": ("That file type is not supported.", "Use a PDF, DOCX or TXT file."),
    "bad_content": ("The file's content does not match its type.", "Check that it is a real PDF, DOCX or TXT file."),
    "empty_file": ("The file is empty.", "Choose a file that has content."),
    "extraction_failed": ("No text could be read from the file.", "It may be scanned images or damaged. Try another copy."),
    "invalid_metadata": ("The department, access level or category is not valid.", "Check the fields and try again."),
    "source_missing": ("The stored copy of that document is missing.", "Upload it again."),
    "unsupported_media_type": ("The server could not read that upload.", "Try again with a PDF, DOCX or TXT file."),
    "bad_multipart": ("The upload was incomplete or damaged.", "Try uploading the file again."),
    "missing_file": ("No file was received.", "Choose a file first."),
    "rate_limited": ("You are sending requests too quickly.", "Please slow down."),
    "server_busy": ("The server is busy with another request.", "Please try again in a few seconds."),
    "already_running": ("An evaluation is already running.", "Wait for it to finish."),
    "llm_quota_exhausted": ("The AI model's usage quota is used up.", "Please try again later (the free quota resets daily)."),
    "llm_rate_limited": ("The AI model is receiving too many requests.", "Please try again in a minute."),
    "llm_unavailable": ("The AI model is temporarily unavailable (high demand).", "Please try again shortly."),
    "llm_timeout": ("The AI model took too long to answer.", "Please try again."),
    "llm_not_configured": ("The AI model is not configured on the server.", "Contact an administrator."),
    "llm_invalid_output": ("The AI model returned an unusable reply.", "Please try again."),
    "internal_error": ("Something went wrong on the server.", "Please try again; if it keeps happening, tell an administrator."),
    "unreachable": ("The API cannot be reached.", "Is it running? Start it with scripts\\run_api.py."),
    "timeout": ("The API did not answer in time.", "It may still be working. Wait a moment before trying again."),
}
_BY_CLASS = {400: "The request was not accepted.", 401: "Please sign in again.", 403: "Not allowed.", 404: "Not found.",
             409: "That conflicts with the current state.", 413: "Too large.", 415: "Unsupported type.",
             422: "Some of what you entered is not valid.", 429: "Too many requests.", 500: "Server error.",
             502: "Server error.", 503: "The service is temporarily unavailable.", 504: "The service timed out."}
# errors after which retrying the same action later can reasonably work
_RETRYABLE = {"rate_limited", "server_busy", "llm_rate_limited", "llm_unavailable", "llm_timeout", "llm_invalid_output",
              "timeout", "internal_error", "unreachable", "llm_quota_exhausted"}


@dataclass(frozen=True)
class Friendly:
    headline: str
    advice: str
    reference: str | None
    retry_after: int | None
    retryable: bool
    sign_out: bool
    fields: tuple[str, ...] = ()

    def text(self) -> str:
        parts = [self.headline, self.advice]
        if self.retry_after:
            parts.append(f"Try again in about {self.retry_after} seconds.")
        if self.fields:
            parts.append("Problem with: " + ", ".join(self.fields) + ".")
        if self.reference:
            parts.append(f"Reference: {self.reference}")
        return " ".join(p for p in parts if p)


def describe(code: str | None, default: str = "The request failed.") -> tuple[str, str]:
    """(headline, advice) for an API or ingestion error code, or (default, "") for an unknown one."""
    return _BY_CODE.get(code or "", (default, ""))


def friendly(exc: ApiClientError) -> Friendly:
    headline, advice = _BY_CODE.get(exc.code) or (_BY_CLASS.get(exc.status, "The request failed."), "")
    fields = tuple(str(d.get("field")) for d in exc.details if isinstance(d, dict) and d.get("field"))[:5]
    return Friendly(headline, advice, exc.request_id, exc.retry_after,
                    exc.code in _RETRYABLE or exc.status in (429, 502, 503, 504), exc.status == 401, fields)
