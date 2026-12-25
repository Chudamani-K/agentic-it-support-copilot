"""Structured (JSON-lines) logging for the API, with a redaction filter in front of every record.

What is logged: request id, method, path (no query string), status, duration, the authenticated user id and role, event
names and counts. What is never logged: request or response bodies, question text, uploaded file content, tokens, headers.
The filter is a second line of defence: it runs `redact_secrets` over every message and every string field, and masks
anything that looks like one of our own tokens or a bearer header.
"""
import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, TextIO

from copilot.secrets import redact_secrets

_BEARER = re.compile(r"(?i)\b(bearer|token)\s+[A-Za-z0-9._~+/=-]{8,}")
_OWN_TOKEN = re.compile(r"itc_[A-Za-z0-9_-]{16,}")
# fields a record may carry (passed with `extra=`); anything else is ignored by the formatter
FIELDS = ("event", "request_id", "method", "path", "status", "duration_ms", "user", "role", "document_id", "chunks",
          "redacted", "outcome", "llm_calls", "exc_type", "code", "count", "detail")


def scrub(text: Any) -> str:
    s = _OWN_TOKEN.sub("[REDACTED_TOKEN]", _BEARER.sub(r"\1 [REDACTED_TOKEN]", str(text)))
    return redact_secrets(s)[0]


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = scrub(record.getMessage()), None
        for name in FIELDS:
            value = getattr(record, name, None)
            if isinstance(value, str):
                setattr(record, name, scrub(value))
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                                   "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        for name in FIELDS:
            value = getattr(record, name, None)
            if value is not None:
                payload[name] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__          # the type only: messages can hold anything
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    """Attach one JSON handler to the `copilot` logger tree (idempotent). Uvicorn's own loggers are left alone; run it with
    access_log=False, since our middleware writes the access line."""
    logger = logging.getLogger("copilot")
    logger.setLevel(level.upper() if level.upper() in logging.getLevelNamesMapping() else "INFO")
    for h in list(logger.handlers):
        if getattr(h, "_copilot_api", False):
            logger.removeHandler(h)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler._copilot_api = True                                          # type: ignore[attr-defined]
    handler.addFilter(RedactingFilter())
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
