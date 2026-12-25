import json
import re
from typing import Any

from fastapi import APIRouter

from copilot.api.deps import CurrentUser, ServicesDep
from copilot.api.errors import ApiError
from copilot.api.logging_config import scrub
from copilot.api.schemas import AuditOut, ErrorResponse

router = APIRouter(tags=["audit"])
_REQUEST_ID = re.compile(r"^[0-9a-f]{16}$")


def _scrub(value: Any) -> Any:
    """The audit row is redacted when written; this runs the same redactor over everything again on the way out."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    return value


@router.get("/audit/{request_id}", response_model=AuditOut, responses={404: {"model": ErrorResponse}},
            summary="The audit record and decision trace of one chat request (its owner, or an administrator)")
def get_audit(request_id: str, user: CurrentUser, services: ServicesDep) -> AuditOut:
    """Employees and IT staff only ever see their own requests. Anything else, including an id that does not exist,
    answers the same 404, so ids cannot be probed. The trace holds node names, decisions, chunk ids and scores,
    never document text."""
    if not _REQUEST_ID.match(request_id):
        raise ApiError(404, "not_found", "No such request.")
    with services.guard():
        row = services.conn.execute("SELECT * FROM audit_log WHERE request_id = ?", (request_id,)).fetchone()
    if row is None or (user.role != "admin" and row["user_id"] != user.user_id):
        raise ApiError(404, "not_found", "No such request.")
    data = dict(row)
    try:
        trace = json.loads(data.pop("trace_json") or "[]")
    except ValueError:
        trace = []
    data.pop("trace_json", None)
    if user.role != "admin" and data.get("error"):               # a provider's own error text is for administrators only
        data["error"] = str(data["error"]).split(":", 1)[0]
    return AuditOut(**{**_scrub({k: v for k, v in data.items() if k in AuditOut.model_fields}), "trace": _scrub(trace)})
